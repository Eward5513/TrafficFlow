"""Schedule the staged NID -> TID training chains and their audits.

Four chains, one per observation-frequency dataset. Stage A trains the road table (NID) from scratch for
100 epochs. Stage B starts from the same chain's selected stage-A checkpoint (lowest five-seed mean
validation inflow MAE), freezes the road table, trains the week table (TID) with the shared layers for a
fresh 100 epochs. Eight formal trainings in total, at most four at a time, one physical GPU per job.

Coordination
- A job takes a GPU only when ``nvidia-smi`` lists no compute process on that GPU's UUID, twice: once when
  it is chosen and once after the per-UUID lock is held, immediately before dispatch. The lock stays held
  until the child's CUDA context appears, so two launchers cannot start on one card inside that gap.
- Priority follows the process start time of each live queue. This queue waits for an *older* live queue
  that still has a GPU job to place and publishes ``waiting_for_older_queue`` with the reason. Jobs here are
  published as ``queued`` or ``waiting_parent`` (never ``pending``), so an older queue's ``foreign_hold`` does
  not wait for this one and the two cannot wait on each other.
- ``STOP`` in the operations directory pauses new launches, ``max_concurrent.json`` caps formal trainings
  (never above 4), ``--gpus`` limits the cards, and a failed job is retried at most twice. This queue never
  signals or stops another queue's process.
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

OPS_NAME = "mstt_staged_nid_tid_d80_ffn160"
OPS_ROOT = LazyPath(control_dir)
OPS = OPS_ROOT / OPS_NAME
LOCK_DIR = OPS_ROOT / "gpu_uuid_locks"
AUDIT_PACKAGE = "analysis.mstt_staged_nid_tid_d80_ffn160"
AUDIT_DIR = PROJECT_ROOT / "analysis/mstt_staged_nid_tid_d80_ffn160"
AUDIT_DATA = LazyPath(lambda: output_root() / "xuancheng26" / "training_results_3s" / "audits" / OPS_NAME)
PYTHON = sys.executable
CONFIG_DIR = PROJECT_ROOT / "MSTT/configs/id_pretrain"
CONFIG_A = CONFIG_DIR / "staged_nid_d80_ffn160_a_nid.json"
CONFIG_B = CONFIG_DIR / "staged_nid_d80_ffn160_b_tid.json"
OLD_IDENTITY_CONFIG = CONFIG_DIR / "road16_value32_tsf48_ffn96.json"
BASELINE = PROJECT_ROOT / "MSTT/configs/adaptive_capacity_heterogeneity/adaptive32.json"
EXPERIMENT_A = "staged_nid_d80_ffn160_a"
EXPERIMENT_B = "staged_nid_tid_d80_ffn160_b"
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
MAX_TRAINING = 4
MAX_GPU_AUDIT = 4
MAX_CPU_AUDIT = 2
MAX_ATTEMPTS = 2
CONTEXT_WAIT_SECONDS = 420
WAITING_FOR_GPU = {"pending", "retry_pending", "waiting_for_gpu"}
GPU_STATUS_KEYS = ("status", "train_status", "intervene_status", "gpu_status")
STRUCTURE_ERROR_MARKERS = (
    "staged handoff", "staged first batch", "staged epoch", "staged final check", "staged_identity",
    "checkpoint staged_parent_sha256", "stage A trains from scratch",
)
RUNNING = "running"


# ------------------------------------------------------------------ files and logging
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


# ------------------------------------------------------------------ process and GPU inspection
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


# ------------------------------------------------------------------ jobs
def build_jobs() -> list[dict]:
    jobs = []
    for stage, experiment, config in (("A", EXPERIMENT_A, CONFIG_A), ("B", EXPERIMENT_B, CONFIG_B)):
        for frequency, dataset_id in DATASETS:
            jobs.append({
                "job_key": f"{experiment}|{dataset_id}|42|42",
                "stage": stage,
                "stage_name": "nid" if stage == "A" else "tid",
                "frequency": frequency,
                "dataset_id": dataset_id,
                "experiment_id": experiment,
                "config": config.as_posix(),
                "config_sha256": sha256_file(config),
                "model_seed": 42,
                "train_sampling_seed": 42,
                "penetration": "p5_p15",
                "parent_key": None if stage == "A" else f"{EXPERIMENT_A}|{dataset_id}|42|42",
            })
    if len(jobs) != 8 or len({job["job_key"] for job in jobs}) != 8:
        raise RuntimeError("the staged queue must contain 8 distinct training jobs")
    return jobs


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update({
        "run_id": new_run_id("MSTT", spec["dataset_id"]),
        "train_status": "queued" if spec["stage"] == "A" else "waiting_parent",
        "wait_reason": None if spec["stage"] == "A" else f"waiting for parent {spec['parent_key']}",
        "gpu": None, "gpu_uuid": None, "pid": None, "train_attempt": 0, "resume": False,
        "start_time": None, "end_time": None, "exit_code": None, "run_directory": None,
        "failure_reason": None, "train_log": None, "command": None, "parent": None,
        "first_step": "not_started", "first_step_detail": None, "completion": None,
        "heartbeat": None,
    })
    return job


def audit_tasks() -> list[dict]:
    """Offline work. CPU tasks run beside training; GPU tasks claim an idle card and yield to training."""
    tasks = []
    for frequency, dataset_id in DATASETS:
        a_key = f"{EXPERIMENT_A}|{dataset_id}|42|42"
        b_key = f"{EXPERIMENT_B}|{dataset_id}|42|42"
        tasks.extend([
            {"task_key": f"cpu_road|{frequency}", "kind": "cpu", "stage": "road", "frequency": frequency,
             "needs": [a_key], "needs_tasks": []},
            {"task_key": f"cpu_week|{frequency}", "kind": "cpu", "stage": "week", "frequency": frequency,
             "needs": [b_key], "needs_tasks": []},
            {"task_key": f"gpu_road_replace|{frequency}", "kind": "gpu", "stage": "road_replace", "frequency": frequency,
             "needs": [a_key], "needs_tasks": [f"cpu_road|{frequency}"]},
            {"task_key": f"gpu_frozen|{frequency}", "kind": "gpu", "stage": "frozen", "frequency": frequency,
             "needs": [b_key], "needs_tasks": [f"cpu_week|{frequency}"]},
        ])
    return tasks


def empty_task(spec: dict) -> dict:
    task = dict(spec)
    task.update({
        "status": "blocked", "wait_reason": None, "attempt": 0, "pid": None, "gpu": None, "gpu_uuid": None,
        "log": None, "exit_code": None, "failure_reason": None, "start_time": None, "end_time": None,
        "command": None,
    })
    return task


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs = build_jobs()
    task_specs = audit_tasks()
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
        for key in ("config", "config_sha256", "stage", "stage_name", "frequency", "dataset_id", "experiment_id", "parent_key"):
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


def public(items: list[dict]) -> list[dict]:
    return [{key: value for key, value in item.items() if not key.startswith("_")} for item in items]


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
    """Another completed run of this exact experiment recorded in an earlier scheduler pass."""
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    found = []
    for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/*"):
        if "_smoke" in path.parts or not path.is_dir():
            continue
        if verify_run(job, path)[0]:
            found.append(path)
    return sorted(found)[-1] if found else None


def verify_run(job: dict, path: Path) -> tuple[bool, str]:
    """A run belongs to this queue only if its saved identity, lineage, and stage evidence agree."""
    from MSTT.trainer import run_is_complete

    path = Path(path)
    if not run_is_complete(path):
        return False, "run directory is not a finished format-2 result"
    saved = read_json(path / "resolved_config.json")
    model = saved.get("model_config") if isinstance(saved.get("model_config"), dict) else {}
    if str(saved.get("experiment_id")) != job["experiment_id"]:
        return False, "experiment id differs"
    if str(model.get("pretrain_id_axis")) != "staged_nid_tid" or str(model.get("staged_id_stage")) != job["stage_name"]:
        return False, "saved axis or stage differs"
    if int(model.get("d_model", 0)) != 80 or int(model.get("ffn_hidden_dim", 0)) != 160:
        return False, "saved d_model or ffn width differs"
    if str(saved.get("dataset_id")) != job["dataset_id"]:
        return False, "dataset id differs"
    identity = path / "monitoring/identity"
    rows = []
    log_path = identity / "lookup_epoch_log.jsonl"
    if log_path.is_file():
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 100 or any(row.get("status") != "ok" for row in rows):
        return False, f"lookup reconciliation has {len(rows)} rows and is not all ok"
    final = read_json(identity / "final_stage_check.json")
    if final.get("status") != "ok":
        return False, "final stage check is not ok"
    if not (identity / "first_batch.json").is_file():
        return False, "first_batch.json is missing"
    if job["stage"] == "B":
        handoff = read_json(identity / "handoff.json")
        parent = job.get("parent") or {}
        if handoff.get("status") != "ok" or handoff.get("parent_sha256") != parent.get("sha256"):
            return False, "handoff.json is missing, not ok, or names another parent"
        if str(saved.get("staged_parent_sha256")) != str(parent.get("sha256")):
            return False, "resolved config names another parent checkpoint"
    return True, "complete"


def checkpoint_sha(path: Path) -> str:
    return sha256_file(path)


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
    if job["stage"] == "B":
        parent = job.get("parent")
        if not parent:
            raise RuntimeError(f"{job['job_key']} has no parent checkpoint")
        command.extend([
            "--staged-parent-checkpoint", parent["checkpoint"],
            "--staged-parent-sha256", parent["sha256"],
            "--staged-parent-run-dir", parent["run_dir"],
            "--staged-parent-run-id", parent["run_id"],
        ])
    if job.get("resume"):
        directory = locate_run(job)
        checkpoint = None if directory is None else directory / "last_checkpoint.pt"
        if checkpoint is None or not checkpoint.is_file():
            raise RuntimeError(f"{job['job_key']} was marked resume without last_checkpoint.pt")
        command.extend(["--resume", str(checkpoint)])
    return command


def spawn(command: list[str], log_path: Path, gpu: int | None, *, nice: int = 0) -> tuple[subprocess.Popen, object]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "4"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{now()}] gpu={gpu} argv={json.dumps(command)}\n")
    handle.flush()
    argv = (["nice", "-n", str(nice)] + command) if nice else command
    process = subprocess.Popen(
        argv, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    return process, handle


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
        if job["stage"] == "A":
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


def release_children(state: dict) -> None:
    """Stage B becomes eligible as soon as its own chain's stage A is verified complete."""
    by_key = {job["job_key"]: job for job in state["jobs"]}
    for job in state["jobs"]:
        if job["stage"] != "B" or job["train_status"] not in {"waiting_parent"}:
            continue
        parent = by_key[job["parent_key"]]
        if parent["train_status"] == "failed":
            job["train_status"] = "failed"
            job["failure_reason"] = f"parent {parent['job_key']} failed"
            continue
        if parent["train_status"] != "completed":
            job["wait_reason"] = f"waiting for parent {parent['job_key']} ({parent['train_status']})"
            continue
        checkpoint = Path(parent["run_directory"]) / "best_checkpoint.pt"
        if not checkpoint.is_file():
            job["wait_reason"] = f"parent checkpoint {checkpoint} is missing"
            continue
        digest = checkpoint_sha(checkpoint)
        if parent.get("selected_checkpoint_sha256") not in (None, digest):
            job["wait_reason"] = "parent checkpoint hash changed after completion"
            continue
        job["parent"] = {
            "checkpoint": checkpoint.as_posix(), "sha256": digest,
            "run_dir": Path(parent["run_directory"]).as_posix(), "run_id": parent["run_id"],
            "job_key": parent["job_key"],
        }
        job["train_status"] = "queued"
        job["wait_reason"] = "parent released; waiting for a free GPU"
        log_line(f"released {job['job_key']} parent_sha256={digest[:12]}")


def check_first_step(job: dict) -> None:
    """Background acceptance of the first formal batch: finite loss, identity checks, monitoring files."""
    if job.get("first_step") in {"accepted", "failed"} or job.get("train_status") != RUNNING:
        return
    log_path = job.get("train_log")
    run_dir = locate_run(job)
    if not log_path or not Path(log_path).is_file() or run_dir is None:
        return
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    identity = run_dir / "monitoring/identity"
    first = read_json(identity / "first_batch.json")
    marker = [line for line in text.splitlines() if "first_step loss=" in line]
    if not first or not marker:
        return
    detail = {"checked_at": now(), "first_step_line": marker[-1], "first_batch": first}
    problems = []
    loss = first.get("loss")
    if not isinstance(loss, (int, float)) or loss != loss or abs(loss) == float("inf"):
        problems.append("loss is not finite")
    stage = job["stage"]
    road, week = first.get("road", {}), first.get("week", {})
    if stage == "A" and not (road.get("state") == "trainable" and week.get("state") == "not_enabled"):
        problems.append("stage A road/week states are wrong")
    if stage == "B" and not (road.get("state") == "frozen" and week.get("state") == "trainable" and road.get("equals_parent")):
        problems.append("stage B road/week states or frozen equality are wrong")
    if stage == "B":
        handoff = read_json(identity / "handoff.json")
        detail["handoff"] = {key: handoff.get(key) for key in ("status", "max_abs_diff", "parent_epoch_no", "parent_sha256")}
        if handoff.get("status") != "ok":
            problems.append("handoff is not ok")
    monitoring = run_dir / "monitoring"
    files = {name: (monitoring / name).is_file() for name in ("steps.jsonl", "manifest.json")}
    detail["monitoring_files"] = files
    detail["identity_files"] = sorted(path.name for path in identity.iterdir())[:40] if identity.is_dir() else []
    detail["gpu"] = job.get("gpu")
    detail["gpu_uuid"] = job.get("gpu_uuid")
    detail["pid"] = job.get("pid")
    job["first_step"] = "failed" if problems else "accepted"
    detail["problems"] = problems
    job["first_step_detail"] = {"status": job["first_step"], "problems": problems, "checked_at": detail["checked_at"]}
    atomic_write(OPS / "acceptance" / f"{job['stage']}_{job['frequency']}_first_step.json", detail)
    log_line(f"first step {job['first_step']} {job['job_key']} gpu={job.get('gpu')} pid={job.get('pid')} problems={problems}")


# ------------------------------------------------------------------ audit tasks
def task_command(task: dict, state: dict) -> list[str]:
    jobs = {job["job_key"]: job for job in state["jobs"]}
    if task["stage"] in {"road", "road_replace"}:
        chain_a = jobs[task["needs"][0]]
        chain_b = jobs[f"{EXPERIMENT_B}|{chain_a['dataset_id']}|42|42"]
    else:
        chain_b = jobs[task["needs"][0]]
        chain_a = jobs[chain_b["parent_key"]]
    return [
        PYTHON, "-m", f"{AUDIT_PACKAGE}.run_task",
        "--stage", task["stage"],
        "--frequency", task["frequency"],
        "--a-run-dir", str(chain_a.get("run_directory") or ""),
        "--b-run-dir", str(chain_b.get("run_directory") or ""),
        "--output-root", AUDIT_DATA.as_posix(),
        "--device", "cuda:0" if task["kind"] == "gpu" else "cpu",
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
        else:
            if why.endswith("failed"):
                task["status"] = "failed"
                task["failure_reason"] = why
            else:
                task["status"] = "blocked" if task["status"] == "blocked" else task["status"]
                task["wait_reason"] = why


def task_done(task: dict) -> bool:
    marker = AUDIT_DATA / "markers" / f"{task['stage']}_{task['frequency']}.done.json"
    payload = read_json(marker)
    return payload.get("status") == "complete"


# ------------------------------------------------------------------ preflight
def verify(allowed: list[int]) -> dict:
    """CPU-only structure check plus the manifests this queue will read. Raises before any GPU job exists."""
    import numpy as np
    import torch

    from MSTT.config import load_config, task_spec, validate_config
    from MSTT.model.graph import build_spatial_graph
    from MSTT.model.mstt import MSTT
    from MSTT.trainer import build_optimizer, model_config

    graph_cache = {}

    def build(path: Path):
        config = load_config(path)
        validate_config(config)
        built = model_config(config, task_spec("AllSpC2All"))
        nodes = int(config["num_nodes"])
        if nodes not in graph_cache:
            graph_cache[nodes] = build_spatial_graph(np.zeros((nodes, nodes), dtype=np.uint8), "bidirectional")
        torch.manual_seed(42)
        model = MSTT(built, graph_cache[nodes], target_mean=np.ones(4, dtype=np.float32), target_std=np.ones(4, dtype=np.float32))
        return config, model

    config_a, model_a = build(CONFIG_A)
    config_b, model_b = build(CONFIG_B)
    names_a = {name: tuple(param.shape) for name, param in model_a.state_dict().items()}
    names_b = {name: tuple(param.shape) for name, param in model_b.state_dict().items()}
    if names_a != names_b:
        raise RuntimeError("stage A and B state_dict keys or shapes differ")
    report_a, report_b = model_a.staged_parameter_report(), model_b.staged_parameter_report()
    nodes = int(config_a["num_nodes"])
    if (report_a["road"]["total"], report_a["week"]["total"]) != (nodes * 16, 2016 * 16):
        raise RuntimeError(f"table sizes {report_a}")
    if report_b["all"]["trainable"] - report_a["all"]["trainable"] != (2016 - nodes) * 16:
        raise RuntimeError(f"B-A trainable difference {report_b['all']['trainable'] - report_a['all']['trainable']}")
    for label, model in (("A", model_a), ("B", model_b)):
        block, first, last = model.blocks[0], model.projection.mlp[0], model.projection.mlp[-1]
        shapes = {
            "ffn_in": [int(block.ffn.w_gate.in_features), int(block.ffn.w_gate.out_features)],
            "ffn_value": [int(block.ffn.w_value.in_features), int(block.ffn.w_value.out_features)],
            "ffn_out": [int(block.ffn.w_out.in_features), int(block.ffn.w_out.out_features)],
            "head": [int(model.head.proj.in_features), int(model.head.proj.out_features)],
            "projection": [int(first.in_features), int(first.out_features), int(last.out_features)],
            "heads": [int(block.temporal.num_heads), int(block.temporal.head_dim)],
        }
        want = {"ffn_in": [80, 160], "ffn_value": [80, 160], "ffn_out": [160, 80], "head": [960, 4],
                "projection": [84, 32, 4], "heads": [4, 20]}
        if shapes != want:
            raise RuntimeError(f"stage {label} shapes {shapes}")
        if model.adaptive is not None or model.io_gate is not None or model.inflow_statistics is not None:
            raise RuntimeError(f"stage {label} built a disabled module")
        if any("tod_embedding" in n or "dow_embedding" in n for n, _ in model.named_parameters()):
            raise RuntimeError(f"stage {label} has a TOD/DOW table")
    # B must reproduce A exactly before the first update once A's weights are loaded.
    with torch.no_grad():
        for name, param in model_a.named_parameters():
            if name != "embedding.week_embedding.weight":
                param.add_(0.05 * torch.randn_like(param))
    model_b.load_state_dict(model_a.state_dict(), strict=True)
    model_b.embedding.apply_stage_freeze()
    torch.manual_seed(0)
    values = torch.randn(2, 12, nodes, 6)
    tod = torch.arange(12).view(1, 12).repeat(2, 1)
    dow = torch.full((2, 12), 2, dtype=torch.long)
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a.forward_with_aux(values, tod, dow)
        out_b = model_b.forward_with_aux(values, tod, dow)
        emb_a, emb_b = model_a.embedding(values, tod, dow), model_b.embedding(values, tod, dow)
    gaps = {
        "raw": float((out_a["raw_pred"] - out_b["raw_pred"]).abs().max()),
        "final": float((out_a["final_pred"] - out_b["final_pred"]).abs().max()),
        "embedding": float((emb_a - emb_b).abs().max()),
    }
    if max(gaps.values()) != 0.0:
        raise RuntimeError(f"stage B does not reproduce stage A before the first update: {gaps}")
    opt_a = sum(p.numel() for g in build_optimizer(model_a, config_a).param_groups for p in g["params"])
    opt_b = sum(p.numel() for g in build_optimizer(model_b, config_b).param_groups for p in g["params"])
    if (opt_a, opt_b) != (report_a["all"]["trainable"], report_b["all"]["trainable"]):
        raise RuntimeError(f"optimizer parameters {opt_a}/{opt_b} differ from trainable counts")
    # Resolved-config diff against the old identity config, kept for the record.
    old = load_config(OLD_IDENTITY_CONFIG)
    diff = {}
    for label, config in (("A", config_a), ("B", config_b)):
        diff[label] = {
            key: {"old_identity_ffn96_road": old.get(key), "this_stage": config.get(key)}
            for key in sorted(set(old) | set(config))
            if old.get(key) != config.get(key)
        }
    # Manifests and node mappings of every dataset this queue reads.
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
        ["git", "status", "--porcelain", "--", "MSTT", "analysis/mstt_staged_nid_tid_d80_ffn160", "data_root.py"],
        cwd=str(PROJECT_ROOT), check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    structure = {
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), check=True, capture_output=True, text=True).stdout.strip(),
        "uncommitted_relevant_changes": status,
        "configs": {"A": {"path": CONFIG_A.as_posix(), "sha256": sha256_file(CONFIG_A)},
                    "B": {"path": CONFIG_B.as_posix(), "sha256": sha256_file(CONFIG_B)}},
        "parameters": {"A": report_a, "B": report_b, "trainable_difference_B_minus_A": report_b["all"]["trainable"] - report_a["all"]["trainable"]},
        "state_dict_keys": len(names_a),
        "b_reproduces_a_before_first_update": gaps,
        "optimizer_numel": {"A": opt_a, "B": opt_b},
        "shapes": want,
        "road_table": [nodes, 16], "week_table": [2016, 16],
        "manifests": manifests,
        "gpus": allowed,
    }
    OPS.mkdir(parents=True, exist_ok=True)
    atomic_write(OPS / "structure_check.json", structure)
    atomic_write(OPS / "config_diff_vs_old_identity.json", diff)
    log_line(
        f"structure ok: trainable A={report_a['all']['trainable']} B={report_b['all']['trainable']} "
        f"road={report_a['road']['total']} week={report_a['week']['total']} B==A before update gaps={gaps}"
    )
    return structure


# ------------------------------------------------------------------ status files
def write_status(state: dict, extra: dict) -> None:
    rows = []
    for job in state["jobs"]:
        rows.append({key: job.get(key) for key in (
            "stage", "frequency", "dataset_id", "experiment_id", "run_id", "train_status", "wait_reason", "gpu",
            "gpu_uuid", "pid", "train_attempt", "first_step", "run_directory", "train_log", "failure_reason",
            "config_sha256", "command", "parent", "completion")})
    tasks = [{key: task.get(key) for key in ("task_key", "kind", "status", "wait_reason", "gpu", "pid", "log", "failure_reason")}
             for task in state["tasks"]]
    atomic_write(OPS / "status.json", {"updated_at": now(), "scheduler_pid": os.getpid(), **extra, "jobs": rows, "tasks": tasks})


# ------------------------------------------------------------------ main loop
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule the staged NID -> TID chains.")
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
        elif job["train_status"] in {"queued", "waiting_parent", "retry_queued"}:
            existing = finished_elsewhere(job) if job["stage"] == "A" or job.get("parent") else None
            if existing is not None:
                job["run_directory"] = existing.as_posix()
                job["run_id"] = existing.name
                job["train_status"] = "completed"
                job["completion"] = {"verified": True, "checked_at": now(), "detail": "found complete on restart"}
                if job["stage"] == "A":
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
        print("another staged NID/TID scheduler holds the lock", file=sys.stderr)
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
        # Reclaim finished children.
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
                task["gpu"] = None
                if process.returncode == 0 and task_done(task):
                    task["status"] = "completed"
                    task["end_time"] = now()
                    log_line(f"task completed {ident}")
                else:
                    task["failure_reason"] = f"exit={process.returncode}"
                    task["status"] = "retry_queued" if int(task.get("attempt") or 0) < MAX_ATTEMPTS else "failed"
                    log_line(f"task {task['status']} {ident} exit={process.returncode}")
            del running[key]
        for job in state["jobs"]:
            if job["train_status"] == RUNNING and job["job_key"] and f"train:{job['job_key']}" not in running:
                if not pid_alive(job.get("pid")):
                    note_train_finished(job, None)
        for task in state["tasks"]:
            if task["status"] == RUNNING and f"task:{task['task_key']}" not in running and not pid_alive(task.get("pid")):
                task["pid"] = None
                task["status"] = "completed" if task_done(task) else "retry_queued"
        release_children(state)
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
        mine |= {int(task["gpu"]) for task in state["tasks"] if task.get("gpu") is not None and task["status"] == RUNNING}
        occupied = {index for index, card in cards.items() if card["pids"]} | mine
        hold, waiting = older_queue_hold(my_start)
        paused = (OPS / "STOP").is_file()
        cap = max_training(allowed)
        training_running = sum(1 for job in state["jobs"] if job["train_status"] == RUNNING)
        queued_training = [job for job in state["jobs"] if job["train_status"] == "queued"]
        free_cards = [index for index in allowed if index in cards and index not in occupied]
        reason = None
        if paused:
            reason = "paused by STOP"
        elif hold is not None:
            reason = hold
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
            if job["stage"] == "B":
                parent = job.get("parent") or {}
                if not parent or sha256_file(Path(parent["checkpoint"])) != parent["sha256"]:
                    job["train_status"] = "waiting_parent"
                    job["wait_reason"] = "parent checkpoint changed or is missing; re-releasing"
                    job["parent"] = None
                    continue
            try:
                command = train_command(job)
            except RuntimeError as exc:
                job["train_status"] = "failed"
                job["failure_reason"] = str(exc)
                continue
            attempt = int(job.get("train_attempt") or 0) + 1
            log_path = OPS / "logs" / f"train_{job['stage']}_{job['frequency']}_{attempt}.log"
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
            job["first_step"] = "not_started" if job.get("first_step") != "accepted" else "accepted"
            running[f"train:{job['job_key']}"] = (process, handle)
            training_running += 1
            occupied.add(gpu)
            log_line(f"started train {job['job_key']} gpu={gpu} uuid={cards[gpu]['uuid']} pid={process.pid} run_id={job['run_id']}")
            atomic_write(OPS / "argv" / f"train_{job['stage']}_{job['frequency']}_{attempt}.json", {
                "job_key": job["job_key"], "gpu": gpu, "gpu_uuid": cards[gpu]["uuid"], "pid": int(process.pid),
                "env": {"CUDA_VISIBLE_DEVICES": str(gpu)}, "argv": command, "time": now(),
            })
            with (OPS / "launch_records.jsonl").open("a", encoding="utf-8") as record:
                record.write(json.dumps({
                    "time": now(), "kind": "train", "job_key": job["job_key"], "stage": job["stage"],
                    "gpu": gpu, "gpu_uuid": cards[gpu]["uuid"], "pid": int(process.pid), "run_id": job["run_id"],
                    "config_sha256": job["config_sha256"], "parent": job.get("parent"), "log": job["train_log"],
                    "resume": bool(job.get("resume")), "attempt": attempt,
                }, ensure_ascii=False) + "\n")
        # CPU audits run beside training (niced, 4 threads).
        cpu_running = sum(1 for task in state["tasks"] if task["kind"] == "cpu" and task["status"] == RUNNING)
        for task in state["tasks"]:
            if task["kind"] != "cpu" or task["status"] != "queued" or cpu_running >= MAX_CPU_AUDIT:
                continue
            if not (AUDIT_DIR / "run_task.py").is_file():
                task["wait_reason"] = "audit code is not installed yet"
                continue
            command = task_command(task, state)
            attempt = int(task.get("attempt") or 0) + 1
            log_path = OPS / "logs" / f"task_{task['stage']}_{task['frequency']}_{attempt}.log"
            process, handle = spawn(command, log_path, None, nice=10)
            task.update({"status": RUNNING, "attempt": attempt, "pid": int(process.pid), "log": log_path.as_posix(),
                         "command": command, "start_time": now(), "wait_reason": None})
            running[f"task:{task['task_key']}"] = (process, handle)
            cpu_running += 1
            log_line(f"started cpu task {task['task_key']} pid={process.pid}")
        # GPU audits claim an idle card only when no formal training is waiting for one.
        gpu_running = sum(1 for task in state["tasks"] if task["kind"] == "gpu" and task["status"] == RUNNING)
        waiting_training = any(job["train_status"] in {"queued"} for job in state["jobs"])
        for task in state["tasks"]:
            if task["kind"] != "gpu" or task["status"] != "queued":
                continue
            if reason is not None:
                task["wait_reason"] = reason
                continue
            if waiting_training:
                task["wait_reason"] = "formal training has priority for idle GPUs"
                continue
            if gpu_running >= MAX_GPU_AUDIT:
                task["wait_reason"] = "GPU audit cap reached"
                continue
            if not (AUDIT_DIR / "run_task.py").is_file():
                task["wait_reason"] = "audit code is not installed yet"
                continue
            free_cards = [index for index in allowed if index in cards and index not in occupied]
            if not free_cards:
                task["wait_reason"] = f"no idle GPU among {allowed}"
                continue
            gpu = free_cards[0]
            command = task_command(task, state)
            attempt = int(task.get("attempt") or 0) + 1
            log_path = OPS / "logs" / f"task_{task['stage']}_{task['frequency']}_{attempt}.log"
            launched = launch_on_gpu(task, gpu, cards, command, log_path, task["task_key"], my_start)
            if launched is None or launched == "withdrawn":
                continue
            process, handle = launched
            task.update({"status": RUNNING, "attempt": attempt, "pid": int(process.pid), "gpu": gpu,
                         "gpu_uuid": cards[gpu]["uuid"], "log": log_path.as_posix(), "command": command,
                         "start_time": now(), "wait_reason": None})
            running[f"task:{task['task_key']}"] = (process, handle)
            occupied.add(gpu)
            gpu_running += 1
            log_line(f"started gpu task {task['task_key']} gpu={gpu} pid={process.pid}")
        atomic_write(OPS / "state.json", {
            "gpus": allowed, "jobs": public(state["jobs"]), "tasks": public(state["tasks"]), "updated_at": now(),
        })
        write_status(state, {"polls": polls, "hold": hold, "paused": paused, "training_running": training_running,
                             "free_gpus": free_cards, "cap": cap})
        atomic_write(OPS / "heartbeat.json", {
            "time": now(), "scheduler_pid": os.getpid(), "polls": polls, "training_running": training_running,
            "queued": [job["job_key"] for job in state["jobs"] if job["train_status"] == "queued"],
            "waiting_parent": [job["job_key"] for job in state["jobs"] if job["train_status"] == "waiting_parent"],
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
            else:
                log_line("all work terminal; no report module installed")
                return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
