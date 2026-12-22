"""Schedule the four joint NID16 + TOW16 trainings and their CPU audits.

One model, ``joint_nid16_tow16_value32_tsf64_ffn176`` (``pretrain_id_axis=road_week``), trained from scratch
on each of the four observation-frequency datasets (30 min, 1 h, 2 h, day; p5_p15, model seed 42, train
sampling seed 42). Four formal trainings in total, at most one per GPU.

Coordination (same rules as the staged NID/TID queue)
- A job takes a GPU only when ``nvidia-smi`` lists no compute process on that GPU's UUID, twice: once when it is
  chosen and once after the per-UUID lock is held, immediately before dispatch.
- This queue waits for an *older* live queue that still has a GPU job to place, never kills or signals another
  queue's process, and is paused by ``STOP`` in the operations directory. ``max_concurrent.json`` caps formal
  trainings (never above 4), ``--gpus`` limits the cards, and a failed job is retried at most twice
  (resuming from ``last_checkpoint.pt`` when one exists).
- Audits start after their own training is verified complete. The replay stages (screen/full/test) take a GPU
  that this queue's training has freed and nobody else uses (same per-UUID lock and double check as training;
  ``max_gpu_audit.json``, default 4) while no training of this queue waits for a card. Everything else runs on the
  CPU (``CUDA_VISIBLE_DEVICES=""``): at most ``max_cpu_audit.json`` (default 2) at a time, and the cap drops to 1 when the machine is busy
  (1-minute load above 60 percent of the cores, or less than 96 GiB available memory), so they do not fight the
  training input pipelines or each other for CPU. Each audit process uses ``AUDIT_THREADS`` BLAS threads.
"""

from __future__ import annotations

import argparse
import fcntl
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
from task_runtime import LazyPath, control_dir  # noqa: E402

OPS_NAME = "mstt_id_joint"
OPS_ROOT = LazyPath(control_dir)
OPS = OPS_ROOT / OPS_NAME
LOCK_DIR = OPS_ROOT / "gpu_uuid_locks"
AUDIT_PACKAGE = "analysis.mstt_id_joint_audit"
AUDIT_DIR = PROJECT_ROOT / "analysis/mstt_id_joint_audit"
AUDIT_DATA = LazyPath(lambda: output_root() / "xuancheng26" / "training_results_3s" / "audits" / OPS_NAME)
PYTHON = sys.executable
CONFIG = PROJECT_ROOT / "MSTT/configs/id_joint/joint_nid16_tow16_value32_tsf64_ffn176.json"
EXPERIMENT = "joint_nid16_tow16_value32_tsf64_ffn176"
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
AUDIT_STAGES = ("static", "screen", "full", "test")  # each needs the previous one of the same frequency
MAX_TRAINING = 4
MAX_CPU_AUDIT = 2
MIN_AVAILABLE_GIB = 96
AUDIT_THREADS = 8
TRAIN_THREADS = 4
MAX_ATTEMPTS = 2
CONTEXT_WAIT_SECONDS = 420
WAITING_FOR_GPU = {"pending", "retry_pending", "waiting_for_gpu"}
GPU_STATUS_KEYS = ("status", "train_status", "intervene_status", "gpu_status")
STRUCTURE_ERROR_MARKERS = ("joint first batch", "joint final check", "joint epoch", "joint_identity", "road_week")
RUNNING = "running"


def spawn(command: list[str], log_path: Path, gpu: int | None, *, nice: int = 0, threads: int = TRAIN_THREADS):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = str(int(threads))
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{now()}] gpu={gpu} threads={threads} argv={json.dumps(command)}\n")
    handle.flush()
    argv = (["nice", "-n", str(nice)] + command) if nice else command
    process = subprocess.Popen(
        argv, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    return process, handle


# ------------------------------------------------------------------ generic helpers shared with the staged queue
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log_line(text: str) -> None:
    OPS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {text}"
    print(line, flush=True)
    with (OPS / "scheduler.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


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
    by_uuid: dict[str, int] = {}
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
        if uuid in by_uuid:
            cards[by_uuid[uuid]]["pids"].add(int(pid_text))
    if not cards:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return cards


def pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def proc_start_ticks(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
        return int(text.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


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


def stop_own_process(pid: int) -> None:
    """Terminate only a process this scheduler started (its own process group)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(int(pid), sig)
        except (OSError, ProcessLookupError):
            try:
                os.kill(int(pid), sig)
            except OSError:
                return
        deadline = time.time() + 10
        while time.time() < deadline and pid_alive(pid):
            time.sleep(0.2)
        if not pid_alive(pid):
            return


def older_queue_hold(my_start: int | None) -> tuple[str | None, list[str]]:
    """Wait only for a live queue that started before this one and still has a GPU job to place."""
    waiting: list[str] = []
    if not OPS_ROOT.is_dir():
        return None, waiting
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
        theirs = proc_start_ticks(pid)
        if my_start is not None and theirs is not None and theirs >= my_start:
            continue  # a newer queue yields to this one
        payload = read_json(state_path)
        for job in payload.get("jobs") or []:
            for key in GPU_STATUS_KEYS:
                if job.get(key) in WAITING_FOR_GPU:
                    waiting.append(f"{state_path.parent.name}:{job.get('job_key') or job.get('frequency')}:{key}={job.get(key)}")
                    break
    if waiting:
        return "waiting for an older queue that still has GPU jobs to place: " + ", ".join(waiting[:8]), waiting
    return None, waiting


def public(items: list[dict]) -> list[dict]:
    return [{key: value for key, value in item.items() if not key.startswith("_")} for item in items]


class GpuLock:
    """Per-UUID launch lock. Held from the second idle check until the child owns a CUDA context."""

    def __init__(self, uuid: str) -> None:
        LOCK_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOCK_DIR / f"{uuid}.lock"
        self.handle = None

    def acquire(self) -> bool:
        handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self.handle = handle
        return True

    def record(self, pid: int | None, label: str) -> None:
        if self.handle is None:
            return
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(json.dumps({
            "supervisor_pid": os.getpid(), "queue": OPS_NAME, "label": label, "child_pid": pid,
            "started_at": now(),
        }) + "\n")
        self.handle.flush()

    def release(self) -> None:
        if self.handle is not None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None


def withdraw(label: str, process: subprocess.Popen, handle, reason: str) -> None:
    stop_own_process(int(process.pid))
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    if handle is not None:
        handle.close()
    log_line(f"withdrew {label}: {reason}")


def launch_on_gpu(item: dict, gpu: int, cards: dict, command: list[str], log_path: Path, label: str, my_start, nice: int = 0):
    """Lock, recheck, dispatch, then wait for the child's CUDA context. Returns (process, handle) or None."""
    uuid = cards[gpu]["uuid"]
    lock = GpuLock(uuid)
    if not lock.acquire():
        item["wait_reason"] = f"GPU {gpu} launch lock is held by another launcher"
        return None
    try:
        fresh = query_gpus()
        if fresh[gpu]["pids"]:
            item["wait_reason"] = f"GPU {gpu} has compute processes {sorted(fresh[gpu]['pids'])}"
            return None
        hold, _ = older_queue_hold(my_start)
        if hold is not None:
            item["wait_reason"] = hold
            return None
        if (OPS / "STOP").is_file():
            item["wait_reason"] = "paused by STOP"
            return None
        lock.record(None, label)
        process, handle = spawn(command, log_path, gpu, nice=nice)
        lock.record(int(process.pid), label)
        deadline = time.time() + CONTEXT_WAIT_SECONDS
        while time.time() < deadline:
            if process.poll() is not None:
                break  # exited early; the caller classifies it through the normal reclaim path
            time.sleep(2)
            try:
                seen = query_gpus()
            except (OSError, subprocess.CalledProcessError, RuntimeError):
                continue
            pids = seen[gpu]["pids"]
            foreign = {pid for pid in pids if not descendant_of(int(pid), int(process.pid))}
            if foreign:
                withdraw(label, process, handle, f"foreign pids {sorted(foreign)} appeared on GPU {gpu}")
                item["wait_reason"] = f"withdrew from GPU {gpu}; foreign pids {sorted(foreign)}"
                return "withdrawn"
            if pids:
                item["gpu_context_pids"] = sorted(int(pid) for pid in pids)
                break
        return process, handle
    finally:
        lock.release()


def structure_failure(log_path: str | None) -> str | None:
    if not log_path or not Path(log_path).is_file():
        return None
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")[-12000:]
    for marker in STRUCTURE_ERROR_MARKERS:
        if marker in text:
            return marker
    return None


def prepare_retry(job: dict) -> None:
    directory = locate_run(job)
    checkpoint = None if directory is None else directory / "last_checkpoint.pt"
    job["resume"] = bool(checkpoint is not None and checkpoint.is_file())
    if not job["resume"]:
        job["run_id"] = new_run_id("MSTT", job["dataset_id"])
    job["train_status"] = "queued"
    job["wait_reason"] = "retry after a failed attempt"


def task_done(task: dict) -> bool:
    marker = AUDIT_DATA / "markers" / f"{task['stage']}_{task['frequency']}.done.json"
    payload = read_json(marker)
    return payload.get("status") == "complete"


def checkpoint_sha(path: Path) -> str:
    return sha256_file(path)



# ------------------------------------------------------------------ jobs
def build_jobs() -> list[dict]:
    jobs = []
    for frequency, dataset_id in DATASETS:
        jobs.append({
            "job_key": f"{EXPERIMENT}|{dataset_id}|42|42",
            "frequency": frequency,
            "dataset_id": dataset_id,
            "experiment_id": EXPERIMENT,
            "config": CONFIG.as_posix(),
            "config_sha256": sha256_file(CONFIG),
            "model_seed": 42,
            "train_sampling_seed": 42,
            "penetration": "p5_p15",
        })
    if len(jobs) != 4 or len({job["job_key"] for job in jobs}) != 4:
        raise RuntimeError("the joint queue must contain exactly 4 distinct training jobs")
    return jobs


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update({
        "run_id": new_run_id("MSTT", spec["dataset_id"]),
        "train_status": "queued", "wait_reason": None,
        "gpu": None, "gpu_uuid": None, "pid": None, "train_attempt": 0, "resume": False,
        "start_time": None, "end_time": None, "exit_code": None, "run_directory": None,
        "failure_reason": None, "train_log": None, "command": None,
        "first_step": "not_started", "first_step_detail": None, "completion": None, "heartbeat": None,
    })
    return job


def audit_tasks() -> list[dict]:
    """CPU audits per frequency: static structure -> fixed-validation screen -> full 5-seed validation -> test replay."""
    tasks = []
    for frequency, dataset_id in DATASETS:
        previous = None
        for stage in AUDIT_STAGES:
            tasks.append({
                "task_key": f"{stage}|{frequency}", "kind": "cpu", "stage": stage, "frequency": frequency,
                "needs": [f"{EXPERIMENT}|{dataset_id}|42|42"], "needs_tasks": [] if previous is None else [previous],
            })
            previous = f"{stage}|{frequency}"
    return tasks


def empty_task(spec: dict) -> dict:
    task = dict(spec)
    task.update({
        "status": "blocked", "wait_reason": None, "attempt": 0, "pid": None, "gpu": None, "gpu_uuid": None,
        "log": None, "exit_code": None, "failure_reason": None, "start_time": None, "end_time": None, "command": None,
    })
    return task


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs, task_specs = build_jobs(), audit_tasks()
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs], "tasks": [empty_task(spec) for spec in task_specs]}
    stored = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in stored.get("jobs", [])}
    jobs = []
    for spec in specs:
        current = known.get(spec["job_key"])
        if current is None:
            jobs.append(empty_job(spec))
            continue
        for key in ("config", "config_sha256", "frequency", "dataset_id", "experiment_id"):
            current[key] = spec[key]
        jobs.append(current)
    known_tasks = {task["task_key"]: task for task in stored.get("tasks", [])}
    tasks = []
    for spec in task_specs:
        current = known_tasks.get(spec["task_key"])
        if current is None:
            tasks.append(empty_task(spec))
        else:
            current.update({key: spec[key] for key in ("kind", "stage", "frequency", "needs", "needs_tasks")})
            tasks.append(current)
    return {"gpus": allowed, "jobs": jobs, "tasks": tasks}


# ------------------------------------------------------------------ run directories and verification
from data_root import training_glob


def locate_run(job: dict) -> Path | None:
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/{job['run_id']}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def finished_elsewhere(job: dict) -> Path | None:
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    found = []
    for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/*"):
        if "_smoke" in path.parts or not path.is_dir():
            continue
        if verify_run(job, path)[0]:
            found.append(path)
    return sorted(found)[-1] if found else None


def verify_run(job: dict, path: Path) -> tuple[bool, str]:
    """A run belongs to this queue only if its saved identity and its joint evidence agree."""
    from MSTT.trainer import run_is_complete

    path = Path(path)
    if not run_is_complete(path):
        return False, "run directory is not a finished format-2 result"
    saved = read_json(path / "resolved_config.json")
    model = saved.get("model_config") if isinstance(saved.get("model_config"), dict) else {}
    if str(saved.get("experiment_id")) != job["experiment_id"]:
        return False, "experiment id differs"
    if str(model.get("pretrain_id_axis")) != "road_week":
        return False, "saved axis is not road_week"
    if int(model.get("d_model", 0)) != 64 or int(model.get("ffn_hidden_dim", 0)) != 176:
        return False, "saved d_model or ffn width differs"
    if str(saved.get("dataset_id")) != job["dataset_id"]:
        return False, "dataset id differs"
    joint = path / "monitoring/identity/joint"
    log_path = joint / "lookup_epoch_log.jsonl"
    rows = []
    if log_path.is_file():
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({int(row["epoch"]) for row in rows}) != 100 or any(row.get("status") != "ok" for row in rows):
        return False, f"lookup reconciliation has {len(rows)} rows and is not all ok"
    if read_json(joint / "final_check.json").get("status") != "ok":
        return False, "final check is not ok"
    if not (joint / "first_batch.json").is_file():
        return False, "first_batch.json is missing"
    return True, "complete"


# ------------------------------------------------------------------ launching
def train_command(job: dict) -> list[str]:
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
    return command


# ------------------------------------------------------------------ phase transitions
def note_train_finished(job: dict, exit_code: int | None) -> None:
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["pid"] = None
    job["gpu"] = None
    directory = locate_run(job)
    if directory is not None:
        job["run_directory"] = directory.as_posix()
    done, why = (False, "run directory is missing")
    if directory is not None:
        done, why = verify_run(job, directory)
    if done and exit_code in (0, None):
        job["train_status"] = "completed"
        job["end_time"] = now()
        job["failure_reason"] = None
        job["wait_reason"] = None
        job["completion"] = {"verified": True, "checked_at": now(), "detail": why}
        checkpoint = Path(job["run_directory"]) / "best_checkpoint.pt"
        job["selected_checkpoint"] = checkpoint.as_posix()
        job["selected_checkpoint_sha256"] = checkpoint_sha(checkpoint)
        log_line(f"train completed {job['job_key']} {job['run_directory']}")
        return
    job["failure_reason"] = f"train exit={exit_code}: {why}"
    structural = structure_failure(job.get("train_log"))
    if structural:
        job["train_status"] = "failed"
        job["failure_reason"] += f"; structural error marker {structural!r}"
    else:
        job["train_status"] = "retry_queued" if int(job.get("train_attempt") or 0) < MAX_ATTEMPTS else "failed"
    log_line(f"train {job['train_status']} {job['job_key']} {job['failure_reason']}")
    with (OPS / "retry_reasons.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": now(), "job_key": job["job_key"], "attempt": job.get("train_attempt"),
                                 "status": job["train_status"], "reason": job["failure_reason"],
                                 "log": job.get("train_log")}, ensure_ascii=False) + "\n")


def check_first_step(job: dict) -> None:
    """Background acceptance of the first formal batch: finite loss, both tables trainable and hit, segments exact."""
    if job.get("first_step") in {"accepted", "failed"} or job.get("train_status") != RUNNING:
        return
    log_path = job.get("train_log")
    run_dir = locate_run(job)
    if not log_path or not Path(log_path).is_file() or run_dir is None:
        return
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    joint = run_dir / "monitoring/identity/joint"
    first = read_json(joint / "first_batch.json")
    marker = [line for line in text.splitlines() if "first_step loss=" in line]
    if not first or not marker:
        return
    detail = {"checked_at": now(), "first_step_line": marker[-1], "first_batch": first}
    problems = []
    loss = first.get("loss")
    if not isinstance(loss, (int, float)) or loss != loss or abs(loss) == float("inf"):
        problems.append("loss is not finite")
    for which in ("road", "week"):
        entry = first.get(which, {})
        if entry.get("state") != "trainable" or not entry.get("in_optimizer_decay_group") or not entry.get("hit_rows"):
            problems.append(f"{which} table is not trainable/in the optimizer/hit")
    segments = first.get("segments", {})
    if not (segments.get("nid_equals_road_table") and segments.get("tow_equals_week_rows_by_real_slot")):
        problems.append("embedding segments do not equal the tables")
    monitoring = run_dir / "monitoring"
    detail["monitoring_files"] = {name: (monitoring / name).is_file() for name in ("steps.jsonl", "manifest.json")}
    detail["joint_files"] = sorted(path.name for path in joint.iterdir())[:40] if joint.is_dir() else []
    detail["gpu"], detail["gpu_uuid"], detail["pid"] = job.get("gpu"), job.get("gpu_uuid"), job.get("pid")
    job["first_step"] = "failed" if problems else "accepted"
    detail["problems"] = problems
    job["first_step_detail"] = {"status": job["first_step"], "problems": problems, "checked_at": detail["checked_at"]}
    atomic_write(OPS / "acceptance" / f"{job['frequency']}_first_step.json", detail)
    log_line(f"first step {job['first_step']} {job['job_key']} gpu={job.get('gpu')} pid={job.get('pid')} problems={problems}")


# ------------------------------------------------------------------ audit tasks
def task_command(task: dict, state: dict, device: str = "cpu") -> list[str]:
    jobs = {job["job_key"]: job for job in state["jobs"]}
    job = jobs[task["needs"][0]]
    return [
        PYTHON, "-m", f"{AUDIT_PACKAGE}.run_task",
        "--stage", task["stage"],
        "--frequency", task["frequency"],
        "--run-dir", str(job.get("run_directory") or ""),
        "--output-root", AUDIT_DATA.as_posix(),
        "--device", device,
    ]


def tasks_ready(task: dict, state: dict) -> tuple[bool, str]:
    jobs = {job["job_key"]: job for job in state["jobs"]}
    tasks = {item["task_key"]: item for item in state["tasks"]}
    for key in task["needs"]:
        status = jobs[key]["train_status"]
        if status == "failed":
            return False, f"dependency {key} failed"
        if status != "completed":
            return False, f"waiting for {key} ({status})"
    for key in task["needs_tasks"]:
        status = tasks[key]["status"]
        if status == "failed":
            return False, f"dependency task {key} failed"
        if status != "completed":
            return False, f"waiting for task {key} ({status})"
    return True, ""


def refresh_tasks(state: dict) -> None:
    for task in state["tasks"]:
        if task["status"] not in {"blocked", "queued", "retry_queued"}:
            continue
        ready, why = tasks_ready(task, state)
        if ready:
            if task["status"] == "blocked":
                task["status"] = "queued"
            task["wait_reason"] = None
        elif why.endswith("failed"):
            task["status"] = "failed"
            task["failure_reason"] = why
        else:
            task["wait_reason"] = why


def available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except (OSError, ValueError):
        pass
    return 0.0


def gpu_audit_limit() -> int:
    """Audits that may use freed GPUs at once (``max_gpu_audit.json``, default 4; 0 sends everything to the CPU path)."""
    payload = read_json(OPS / "max_gpu_audit.json")
    try:
        return max(0, min(int(payload.get("max_gpu_audit", 4)), 8))
    except (TypeError, ValueError):
        return 4


def cpu_audit_cap() -> tuple[int, str]:
    """Dynamic CPU audit concurrency: the configured cap, lowered to 1 when the machine is already busy."""
    payload = read_json(OPS / "max_cpu_audit.json")
    try:
        configured = int(payload.get("max_cpu_audit", MAX_CPU_AUDIT))
    except (TypeError, ValueError):
        configured = MAX_CPU_AUDIT
    configured = max(0, min(configured, 4))
    load = os.getloadavg()[0]
    cores = os.cpu_count() or 1
    memory = available_gib()
    cap, reason = configured, f"configured {configured}"
    if configured > 1 and (load > 0.6 * cores or memory < MIN_AVAILABLE_GIB):
        cap, reason = 1, f"lowered to 1: load {load:.0f}/{cores} cores, {memory:.0f} GiB available"
    return cap, reason


# ------------------------------------------------------------------ preflight
def verify(allowed: list[int]) -> dict:
    """CPU-only structure check of the built model and the manifests this queue reads. No data batch is formed."""
    import numpy as np
    import torch

    from MSTT.config import load_config, task_spec, validate_config
    from MSTT.model.graph import build_spatial_graph
    from MSTT.model.mstt import MSTT
    from MSTT.trainer import build_optimizer, model_config

    config = load_config(CONFIG)
    validate_config(config)
    built = model_config(config, task_spec("AllSpC2All"))
    nodes = int(config["num_nodes"])
    graph = build_spatial_graph(np.zeros((nodes, nodes), dtype=np.uint8), "bidirectional")
    torch.manual_seed(42)
    model = MSTT(built, graph, target_mean=np.ones(4, dtype=np.float32), target_std=np.ones(4, dtype=np.float32))
    report = model.joint_parameter_report()
    if (report["road"]["total"], report["week"]["total"]) != (nodes * 16, 2016 * 16):
        raise RuntimeError(f"identity table sizes {report['road']}, {report['week']}")
    embedding = model.embedding
    if embedding.node_embedding.weight.data_ptr() == embedding.week_embedding.weight.data_ptr():
        raise RuntimeError("NID and TOW tables share storage")
    if tuple(embedding.node_embedding.weight.shape) != (nodes, 16) or tuple(embedding.week_embedding.weight.shape) != (2016, 16):
        raise RuntimeError("identity table shapes differ from 1406x16 and 2016x16")
    block, first, last = model.blocks[0], model.projection.mlp[0], model.projection.mlp[-1]
    shapes = {
        "ffn_gate": [int(block.ffn.w_gate.in_features), int(block.ffn.w_gate.out_features)],
        "ffn_value": [int(block.ffn.w_value.in_features), int(block.ffn.w_value.out_features)],
        "ffn_out": [int(block.ffn.w_out.in_features), int(block.ffn.w_out.out_features)],
        "head": [int(model.head.proj.in_features), int(model.head.proj.out_features)],
        "projection": [int(first.in_features), int(first.out_features), int(last.out_features)],
        "heads": [int(block.temporal.num_heads), int(block.temporal.head_dim)],
        "qkv": [int(block.temporal.qkv.in_features), int(block.temporal.qkv.out_features)],
    }
    want = {"ffn_gate": [64, 176], "ffn_value": [64, 176], "ffn_out": [176, 64], "head": [768, 4],
            "projection": [68, 32, 4], "heads": [4, 16], "qkv": [64, 192]}
    if shapes != want:
        raise RuntimeError(f"built shapes {shapes} differ from {want}")
    if model.adaptive is not None or model.io_gate is not None or model.inflow_statistics is not None:
        raise RuntimeError("a disabled module was built")
    if any("tod_embedding" in n or "dow_embedding" in n for n, _ in model.named_parameters()):
        raise RuntimeError("the joint model has a TOD/DOW table")
    if report["other"]["total"] != 0:
        raise RuntimeError(f"parameters outside the named groups: {report['other']}")
    optimizer = build_optimizer(model, config)
    numel = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    if numel != report["all"]["trainable"]:
        raise RuntimeError(f"optimizer parameters {numel} != trainable {report['all']['trainable']}")
    manifests = {}
    root = data_root() / "xuancheng26/training_data_3s/datasets"
    for _frequency, dataset_id in DATASETS:
        manifest_path = root / dataset_id / "sampling_seeds/seed_42/flow/window_data/split_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mapping = manifest_path.parent / "node_mapping.csv"
        rows = sum(1 for line in mapping.open(encoding="utf-8") if line.strip()) - 1
        manifests[dataset_id] = {
            "num_nodes": manifest.get("num_nodes"), "samples_per_day": manifest.get("samples_per_day"),
            "train_days": len(manifest.get("train") or []), "node_mapping_data_rows": rows,
            "node_mapping_sha256": sha256_file(mapping),
        }
        if manifest.get("num_nodes") != 1406 or rows != 1406 or manifest.get("samples_per_day") != 277:
            raise SystemExit(f"{dataset_id} mapping/window shape is {manifests[dataset_id]}; not padding a row")
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", "MSTT", "analysis/mstt_id_joint_audit", "data_root.py"],
        cwd=str(PROJECT_ROOT), check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    structure = {
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), check=True, capture_output=True, text=True).stdout.strip(),
        "uncommitted_relevant_changes": status,
        "config": {"path": CONFIG.as_posix(), "sha256": sha256_file(CONFIG)},
        "parameters": report, "state_dict_keys": len(model.state_dict()), "optimizer_numel": numel, "shapes": want,
        "road_table": [nodes, 16], "week_table": [2016, 16], "manifests": manifests, "gpus": allowed,
    }
    OPS.mkdir(parents=True, exist_ok=True)
    atomic_write(OPS / "structure_check.json", structure)
    log_line(
        f"structure ok: trainable={report['all']['trainable']} nid={report['road']['total']} tow={report['week']['total']} "
        f"identity_fraction={report['identity_fraction_of_total']:.4f}"
    )
    return structure


# ------------------------------------------------------------------ status files
def write_status(state: dict, extra: dict) -> None:
    rows = [{key: job.get(key) for key in (
        "frequency", "dataset_id", "experiment_id", "run_id", "train_status", "wait_reason", "gpu", "gpu_uuid", "pid",
        "train_attempt", "first_step", "run_directory", "train_log", "failure_reason", "config_sha256", "command",
        "completion")} for job in state["jobs"]]
    tasks = [{key: task.get(key) for key in ("task_key", "kind", "status", "wait_reason", "pid", "log", "failure_reason")}
             for task in state["tasks"]]
    atomic_write(OPS / "status.json", {"updated_at": now(), "scheduler_pid": os.getpid(), **extra, "jobs": rows, "tasks": tasks})


# ------------------------------------------------------------------ main loop
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule the joint NID16 + TOW16 trainings and CPU audits.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def max_training(allowed: list[int]) -> int:
    payload = read_json(OPS / "max_concurrent.json")
    try:
        parsed = int(payload.get("max_concurrent", MAX_TRAINING))
    except (TypeError, ValueError):
        parsed = MAX_TRAINING
    return max(0, min(parsed, MAX_TRAINING, len(allowed)))


def adopt(state: dict) -> None:
    for job in state["jobs"]:
        if job["train_status"] == RUNNING:
            if pid_alive(job.get("pid")) and job["run_id"] in cmdline(job["pid"]):
                log_line(f"adopt train {job['job_key']} pid={job['pid']} gpu={job['gpu']}")
            else:
                note_train_finished(job, job.get("exit_code"))
        elif job["train_status"] in {"queued", "retry_queued"}:
            existing = finished_elsewhere(job)
            if existing is not None:
                job["run_directory"] = existing.as_posix()
                job["run_id"] = existing.name
                job["train_status"] = "completed"
                job["completion"] = {"verified": True, "checked_at": now(), "detail": "found complete on restart"}
                checkpoint = existing / "best_checkpoint.pt"
                job["selected_checkpoint"] = checkpoint.as_posix()
                job["selected_checkpoint_sha256"] = checkpoint_sha(checkpoint)
                log_line(f"already complete {job['job_key']} {existing}")
    for task in state["tasks"]:
        if task["status"] == RUNNING and not pid_alive(task.get("pid")):
            task["pid"] = None
            task["status"] = "completed" if task_done(task) else "retry_queued"
        elif task["status"] in {"queued", "blocked", "retry_queued"} and task_done(task):
            task["status"] = "completed"


def main() -> int:
    args = parse_args()
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    if args.check_only:
        verify(allowed)
        return 0
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another joint scheduler holds the lock", file=sys.stderr)
        return 1
    structure = verify(allowed)
    state = load_state(allowed)
    my_start = proc_start_ticks(os.getpid())
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    atomic_write(OPS / "plan.json", {
        "jobs": public(state["jobs"]), "tasks": public(state["tasks"]), "gpus": allowed,
        "commit": structure["commit"], "max_training": MAX_TRAINING, "scheduler_pid": os.getpid(),
        "scheduler_start_ticks": my_start,
    })
    adopt(state)
    log_line(f"scheduler pid={os.getpid()} gpus={allowed} start_ticks={my_start}")
    running: dict[str, tuple[subprocess.Popen, object]] = {}
    polls = 0
    report_attempts = 0
    while True:
        polls += 1
        for job in state["jobs"]:
            if job["train_status"] == "retry_queued":
                prepare_retry(job)
        for task in state["tasks"]:
            if task["status"] == "retry_queued" and int(task.get("attempt") or 0) < MAX_ATTEMPTS:
                task["status"] = "queued"
        for key, (process, handle) in list(running.items()):
            if process.poll() is None:
                continue
            handle.close()
            kind, ident = key.split(":", 1)
            if kind == "train":
                job = next(item for item in state["jobs"] if item["job_key"] == ident)
                note_train_finished(job, int(process.returncode))
            else:
                task = next(item for item in state["tasks"] if item["task_key"] == ident)
                task["exit_code"] = int(process.returncode)
                task["pid"] = None
                if process.returncode == 0 and task_done(task):
                    task["status"] = "completed"
                    task["end_time"] = now()
                    log_line(f"task completed {ident}")
                else:
                    task["failure_reason"] = f"exit={process.returncode}"
                    task["status"] = "retry_queued" if int(task.get("attempt") or 0) < MAX_ATTEMPTS else "failed"
                    log_line(f"task {task['status']} {ident} exit={process.returncode}")
                    with (OPS / "retry_reasons.jsonl").open("a", encoding="utf-8") as record:
                        record.write(json.dumps({"time": now(), "task_key": ident, "attempt": task.get("attempt"),
                                                 "status": task["status"], "reason": task["failure_reason"],
                                                 "log": task.get("log")}, ensure_ascii=False) + "\n")
            del running[key]
        for job in state["jobs"]:
            if job["train_status"] == RUNNING and f"train:{job['job_key']}" not in running and not pid_alive(job.get("pid")):
                note_train_finished(job, None)
        for task in state["tasks"]:
            if task["status"] == RUNNING and f"task:{task['task_key']}" not in running and not pid_alive(task.get("pid")):
                task["pid"] = None
                task["status"] = "completed" if task_done(task) else "retry_queued"
        refresh_tasks(state)
        for job in state["jobs"]:
            if job["train_status"] == RUNNING:
                job["heartbeat"] = now()
                check_first_step(job)
        try:
            cards = query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
        mine = {int(job["gpu"]) for job in state["jobs"] if job.get("gpu") is not None and job["train_status"] == RUNNING}
        occupied = {index for index, card in cards.items() if card["pids"]} | mine
        hold, _waiting = older_queue_hold(my_start)
        paused = (OPS / "STOP").is_file()
        cap = max_training(allowed)
        training_running = sum(1 for job in state["jobs"] if job["train_status"] == RUNNING)
        queued_training = [job for job in state["jobs"] if job["train_status"] == "queued"]
        free_cards = [index for index in allowed if index in cards and index not in occupied]
        reason = "paused by STOP" if paused else hold
        for job in queued_training:
            if reason is not None:
                job["wait_reason"] = reason
                job["queue_state"] = "waiting_for_older_queue" if hold is not None and not paused else "paused"
                continue
            if training_running >= cap:
                job["wait_reason"] = f"{training_running} formal trainings running (cap {cap})"
                continue
            if not free_cards:
                job["wait_reason"] = f"no idle GPU among {allowed}; occupied={sorted(occupied)}"
                continue
            gpu = free_cards[0]
            try:
                command = train_command(job)
            except RuntimeError as exc:
                job["train_status"] = "failed"
                job["failure_reason"] = str(exc)
                continue
            attempt = int(job.get("train_attempt") or 0) + 1
            log_path = OPS / "logs" / f"train_{job['frequency']}_{attempt}.log"
            launched = launch_on_gpu(job, gpu, cards, command, log_path, job["job_key"], my_start)
            free_cards = [index for index in free_cards if index != gpu]
            if launched is None or launched == "withdrawn":
                job["train_attempt"] = attempt if launched == "withdrawn" else job.get("train_attempt", 0)
                continue
            process, handle = launched
            job["train_attempt"] = attempt
            job["train_status"] = RUNNING
            job["wait_reason"] = None
            job["gpu"] = gpu
            job["gpu_uuid"] = cards[gpu]["uuid"]
            job["pid"] = int(process.pid)
            job["train_log"] = log_path.as_posix()
            job["command"] = command
            job["start_time"] = job.get("start_time") or now()
            job["first_step"] = "accepted" if job.get("first_step") == "accepted" else "not_started"
            running[f"train:{job['job_key']}"] = (process, handle)
            training_running += 1
            occupied.add(gpu)
            log_line(f"started train {job['job_key']} gpu={gpu} uuid={cards[gpu]['uuid']} pid={process.pid} run_id={job['run_id']}")
            atomic_write(OPS / "argv" / f"train_{job['frequency']}_{attempt}.json", {
                "job_key": job["job_key"], "gpu": gpu, "gpu_uuid": cards[gpu]["uuid"], "pid": int(process.pid),
                "env": {"CUDA_VISIBLE_DEVICES": str(gpu)}, "argv": command, "time": now(),
            })
            with (OPS / "launch_records.jsonl").open("a", encoding="utf-8") as record:
                record.write(json.dumps({
                    "time": now(), "kind": "train", "job_key": job["job_key"], "gpu": gpu, "gpu_uuid": cards[gpu]["uuid"],
                    "pid": int(process.pid), "run_id": job["run_id"], "config_sha256": job["config_sha256"],
                    "log": job["train_log"], "resume": bool(job.get("resume")), "attempt": attempt,
                }, ensure_ascii=False) + "\n")
        # CPU audits: dynamic cap, niced, a fixed small thread count, only after their own training is verified.
        cpu_cap, cpu_reason = cpu_audit_cap()
        cpu_running = sum(1 for task in state["tasks"] if task["status"] == RUNNING and task.get("gpu") is None)
        gpu_audit_running = sum(1 for task in state["tasks"] if task["status"] == RUNNING and task.get("gpu") is not None)
        gpu_audit_cap = gpu_audit_limit()
        training_waiting = any(job["train_status"] in {"queued", "retry_queued"} for job in state["jobs"])
        for task in state["tasks"]:
            if task["status"] != "queued":
                continue
            if paused:
                task["wait_reason"] = "paused by STOP"
                continue
            if not (AUDIT_DIR / "run_task.py").is_file():
                task["wait_reason"] = "audit code is not installed yet"
                continue
            # A card that this queue's own training has freed (and that nobody else uses, checked twice under the
            # per-UUID lock) takes the replay stages first; trainings waiting for a card always come before audits.
            if (task["stage"] != "static" and free_cards and not training_waiting and not paused and hold is None
                    and gpu_audit_running < gpu_audit_cap):
                gpu = free_cards[0]
                attempt = int(task.get("attempt") or 0) + 1
                log_path = OPS / "logs" / f"audit_{task['stage']}_{task['frequency']}_{attempt}.log"
                command = task_command(task, state, "cuda:0")
                launched = launch_on_gpu(task, gpu, cards, command, log_path, task["task_key"], my_start)
                free_cards = [index for index in free_cards if index != gpu]
                if launched is not None and launched != "withdrawn":
                    process, handle = launched
                    task.update({"status": RUNNING, "attempt": attempt, "pid": int(process.pid), "log": log_path.as_posix(),
                                 "command": command, "start_time": now(), "wait_reason": None, "gpu": gpu,
                                 "gpu_uuid": cards[gpu]["uuid"], "device": "cuda"})
                    running[f"task:{task['task_key']}"] = (process, handle)
                    occupied.add(gpu)
                    gpu_audit_running += 1
                    log_line(f"started gpu audit {task['task_key']} gpu={gpu} pid={process.pid}")
                    continue
            if cpu_running >= cpu_cap:
                task["wait_reason"] = f"{cpu_running} CPU audits running (cap {cpu_cap}; {cpu_reason})"
                continue
            command = task_command(task, state)
            attempt = int(task.get("attempt") or 0) + 1
            log_path = OPS / "logs" / f"audit_{task['stage']}_{task['frequency']}_{attempt}.log"
            process, handle = spawn(command, log_path, None, nice=10, threads=AUDIT_THREADS)
            task.update({"status": RUNNING, "attempt": attempt, "pid": int(process.pid), "log": log_path.as_posix(),
                         "command": command, "start_time": now(), "wait_reason": None, "gpu": None, "gpu_uuid": None, "device": "cpu"})
            running[f"task:{task['task_key']}"] = (process, handle)
            cpu_running += 1
            log_line(f"started cpu audit {task['task_key']} pid={process.pid} (cap {cpu_cap}; {cpu_reason})")
        atomic_write(OPS / "state.json", {
            "gpus": allowed, "jobs": public(state["jobs"]), "tasks": public(state["tasks"]), "updated_at": now(),
        })
        write_status(state, {"polls": polls, "hold": hold, "paused": paused, "training_running": training_running,
                             "free_gpus": free_cards, "cap": cap, "cpu_audit_cap": cpu_cap, "cpu_audit_cap_reason": cpu_reason})
        atomic_write(OPS / "heartbeat.json", {
            "time": now(), "scheduler_pid": os.getpid(), "polls": polls, "training_running": training_running,
            "queued": [job["job_key"] for job in state["jobs"] if job["train_status"] == "queued"],
            "hold": hold, "paused": paused, "gpu_occupancy": {str(i): sorted(card["pids"]) for i, card in cards.items()},
        })
        if hold is not None and polls % 15 == 1:
            log_line(hold)
        elif not training_running and queued_training and polls % 15 == 1:
            log_line(f"training waits for an idle GPU: {queued_training[0].get('wait_reason')}")
        terminal_jobs = all(job["train_status"] in {"completed", "failed"} for job in state["jobs"])
        terminal_tasks = all(task["status"] in {"completed", "failed"} for task in state["tasks"])
        if terminal_jobs and terminal_tasks and not running:
            if (AUDIT_DIR / "report.py").is_file():
                try:
                    subprocess.run(
                        [PYTHON, "-m", f"{AUDIT_PACKAGE}.report", "--ops", str(OPS), "--audit-data", str(AUDIT_DATA)],
                        cwd=str(PROJECT_ROOT), check=True,
                    )
                    log_line("report written")
                    return 0
                except subprocess.CalledProcessError as exc:
                    report_attempts += 1
                    log_line(f"report failed attempt={report_attempts} exit={exc.returncode}")
                    if report_attempts >= 3:
                        return 1
            elif polls % 15 == 1:
                log_line("all work terminal; waiting for the report module to be installed")
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
