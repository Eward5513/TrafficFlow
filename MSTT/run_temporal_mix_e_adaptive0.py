"""Queue the temporal-mix E model with Adaptive32 removed.

The model config is shared. This machine's task list is
``MSTT/configs/temporal_mix_e_adaptive0/jobs.json``. The committed list is
the two p5_p15 frequencies 30min and 1h. Another machine edits that file;
this module does not name a GPU index or a data-disk path.

A job starts only on a card with no compute process and a free shared GPU
lock. The lock is held until that job leaves the card. ``STOP`` pauses new
launches. A valid ``last_checkpoint.pt`` resumes the same run id. Three
failed attempts block the job. Nothing here is started by importing the module.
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

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data_root import new_run_id, output_root  # noqa: E402
from task_runtime import LazyPath, gpu_lock_dir, scheduler_dir  # noqa: E402
from MSTT.queue_logic import MAX_ATTEMPTS  # noqa: E402

OPS = LazyPath(lambda: scheduler_dir("mstt_temporal_mix_e_adaptive0"))
PYTHON = sys.executable
JOBS_FILE = PROJECT / "MSTT/configs/temporal_mix_e_adaptive0/jobs.json"
EXPERIMENT = "state_aux_gate_tod8_jointhour8_adaptive0_pretrain"
REFERENCE_EXPERIMENT = "state_aux_gate_tod8_jointhour8_projected_all"
OLD_ADAPTIVE0_EXPERIMENT = "state_aux_gate_adaptive0_projected_all_monitor"
FORBIDDEN_EXPERIMENTS = {REFERENCE_EXPERIMENT, OLD_ADAPTIVE0_EXPERIMENT}
EXPECTED_OVERRIDES = {
    "experiment_id": EXPERIMENT,
    "d_model": 64,
    "use_adaptive_embedding": False,
    "adaptive_embedding_dim": None,
    "reference_config_path": "MSTT/configs/time_decomposition/tod_jointhour.json",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} must contain a JSON object")
    return payload


def repo_path(text: str) -> Path:
    raw = Path(text)
    if raw.is_absolute() or any(part in {"", ".", ".."} for part in raw.parts):
        raise SystemExit(f"config path must stay inside the repository: {text}")
    path = PROJECT / raw
    if not path.is_file():
        raise SystemExit(f"missing config file: {raw.as_posix()}")
    return path


def load_plan() -> dict:
    """Read the local task list and refuse anything other than E with Adaptive32 removed."""
    plan = read_json(JOBS_FILE)
    if str(plan.get("experiment_id") or "") != EXPERIMENT:
        raise SystemExit(f"jobs.json experiment_id must be {EXPERIMENT}")
    if str(plan.get("experiment_id")) in FORBIDDEN_EXPERIMENTS:
        raise SystemExit("jobs.json points at an existing E or Adaptive0 experiment")
    config_path = repo_path(str(plan.get("config") or ""))
    reference_path = repo_path(str(plan.get("reference_config") or ""))
    config = read_json(config_path)
    reference = read_json(reference_path)
    if str(reference.get("experiment_id") or "") != REFERENCE_EXPERIMENT:
        raise SystemExit(f"{reference_path.name} is not the temporal-mix E config")
    if str(reference.get("time_layout") or "") != "tod_jointhour":
        raise SystemExit("the reference config is not time_layout=tod_jointhour")
    changes = []
    for key in sorted(set(reference) | set(config)):
        if key not in reference or key not in config or config.get(key) != reference.get(key):
            changes.append(key)
    if set(changes) != set(EXPECTED_OVERRIDES):
        raise SystemExit(f"Adaptive0 config drifted from temporal-mix E: {changes}")
    for key, value in EXPECTED_OVERRIDES.items():
        if config.get(key) != value:
            raise SystemExit(f"{key} must be {value!r}, got {config.get(key)!r}")
    if str(plan.get("reference_config") or "") != str(config.get("reference_config_path") or ""):
        raise SystemExit("jobs.json reference_config and the model reference_config_path differ")
    task = str(plan.get("task") or "")
    penetration = str(plan.get("penetration") or "")
    if task != "AllSpC2All" or penetration != "p5_p15":
        raise SystemExit(f"this queue is AllSpC2All p5_p15, got {task} {penetration}")
    if int(plan.get("model_seed") or 0) != 42 or int(plan.get("train_sampling_seed") or 0) != 42:
        raise SystemExit("model_seed and train_sampling_seed stay 42")
    if int(config.get("model_seed") or 0) != 42 or int(config.get("train_sampling_seed") or 0) != 42:
        raise SystemExit("the model config seeds drifted from 42")
    if int(config.get("epochs") or 0) != 100 or int(config.get("ffn_hidden_dim") or 0) != 176:
        raise SystemExit("epochs and ffn_hidden_dim must stay at the E values 100 and 176")
    if int(config.get("num_heads") or 0) != 4 or config.get("attention_head_dim") is not None:
        raise SystemExit("Adaptive0 keeps 4 heads and a null attention_head_dim")
    rows = plan.get("jobs")
    if not isinstance(rows, list) or len(rows) != 2:
        raise SystemExit("the local task list must contain exactly two jobs")
    jobs = []
    seen_frequency = set()
    seen_dataset = set()
    for row in rows:
        if not isinstance(row, dict):
            raise SystemExit("each job must be an object")
        frequency = str(row.get("frequency") or "")
        dataset_id = str(row.get("dataset_id") or "")
        if not frequency or "/" in frequency or frequency in seen_frequency:
            raise SystemExit(f"invalid frequency {frequency!r}")
        expected_dataset = f"variable_{frequency}_{penetration}"
        if dataset_id != expected_dataset or dataset_id in seen_dataset:
            raise SystemExit(f"{frequency} must use dataset {expected_dataset}, got {dataset_id}")
        seen_frequency.add(frequency)
        seen_dataset.add(dataset_id)
        jobs.append({
            "job_key": f"{EXPERIMENT}|{dataset_id}|42|42",
            "frequency": frequency,
            "dataset_id": dataset_id,
            "experiment_id": EXPERIMENT,
            "config": config_path.relative_to(PROJECT).as_posix(),
            "config_sha256": sha256_file(config_path),
            "model_seed": 42,
            "train_sampling_seed": 42,
            "penetration": penetration,
            "task": task,
        })
    plan["parsed_jobs"] = jobs
    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule temporal-mix E Adaptive0 on free GPUs.")
    parser.add_argument("--gpus", default="", help="comma-separated indices; empty uses every visible card")
    parser.add_argument("--poll-seconds", type=int, default=15)
    return parser.parse_args()


def query_gpus(*, timeout=None) -> dict[int, dict]:
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=timeout,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=timeout,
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
        if uuid not in by_uuid:
            continue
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


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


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


class GpuLease:
    """Exclusive flock on the shared per-UUID lock. The holder keeps the file open."""

    def __init__(self, uuid: str, payload: dict) -> None:
        self.path = gpu_lock_dir() / f"{uuid}.lock"
        self.handle = self.path.open("a+", encoding="utf-8")
        self.uuid = uuid
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(json.dumps(payload) + "\n")
        self.handle.flush()

    def release(self) -> None:
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update({
        "run_id": new_run_id("MSTT", spec["dataset_id"]),
        "status": "pending",
        "mode": "train",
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
    })
    return job


def load_state(allowed: list[int], specs: list[dict]) -> dict:
    path = OPS / "state.json"
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs]}
    state = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in state.get("jobs", []) if isinstance(job, dict)}
    jobs = []
    for spec in specs:
        previous = known.get(spec["job_key"])
        if previous is None:
            jobs.append(empty_job(spec))
            continue
        if str(previous.get("config_sha256") or "") != spec["config_sha256"] and previous.get("status") != "completed":
            previous = empty_job(spec)
            previous["failure_reason"] = "config changed before a completed run; starting a new run id"
        else:
            previous.update({key: spec[key] for key in spec})
        jobs.append(previous)
    return {"gpus": allowed, "jobs": jobs}


def visible_dir(job: dict) -> Path | None:
    """Temp task directory while a run is unfinished, official directory after publish."""
    try:
        from MSTT.config import load_config
        from MSTT.train import mstt_locations, resolve_output_root

        config = load_config(PROJECT / job["config"])
        config["run_id"] = job["run_id"]
        config["dataset_id"] = job["dataset_id"]
        config["experiment_id"] = job["experiment_id"]
        config["train_sampling_seed"] = int(job["train_sampling_seed"])
        config["model_seed"] = int(job["model_seed"])
        official = resolve_output_root(config, explicit_conservation=False)
        if job.get("result_rel"):
            config["result_rel"] = job["result_rel"]
        places = mstt_locations(config, job["task"], job["penetration"], official)
        job["result_rel"] = str(places["result_rel"])
        visible = Path(places["visible"])
    except (OSError, ValueError, SystemExit) as exc:
        log_line(f"run directory lookup failed {job['job_key']}: {exc}")
        raise
    return visible if visible.exists() else None


def published_complete(job: dict) -> Path | None:
    """A published run of this experiment and dataset. This id is not an older Adaptive0 or E run."""
    from MSTT.trainer import run_is_complete

    from experiment_delivery import register_training
    visible_dir(job)
    if not job.get("result_rel"):
        raise ValueError(f"missing locked path for {job['job_key']}")
    path = output_root()/job["result_rel"]
    if path.name == str(job["run_id"]) and path.is_dir() and run_is_complete(path):
        from MSTT.run_contract import assess_run
        if assess_run(path, run_id=path.name, epochs=100)["phase"] == "complete":
            register_training(path, batch=os.environ.get("TRAFFICFLOW_BATCH_ID", "mstt_temporal_mix_e_adaptive0"))
            return path
    return None


def completion(job: dict) -> tuple[bool, str]:
    from MSTT.run_contract import assess_run

    published = published_complete(job)
    if published is not None:
        job["run_directory"] = published.as_posix()
        return True, "existing completed run"
    directory = visible_dir(job)
    if directory is None:
        return False, "run directory is missing"
    job["run_directory"] = directory.as_posix()
    verdict = assess_run(directory, run_id=str(job["run_id"]), epochs=100)
    if verdict["phase"] == "complete":
        return False, "formal publication and archival pending"
    return False, str(verdict.get("reason") or verdict["phase"])


def prepare(job: dict) -> str:
    """Choose a fresh train, a same-run resume, or the final artifact phase. Do not start a second experiment."""
    from MSTT.run_contract import assess_run

    published = published_complete(job)
    if published is not None:
        job["run_directory"] = published.as_posix()
        job["status"] = "completed"
        job["failure_reason"] = None
        return "completed"
    directory = visible_dir(job)
    verdict = assess_run(directory, run_id=str(job["run_id"]), epochs=100)
    phase = str(verdict["phase"])
    if directory is not None:
        job["run_directory"] = directory.as_posix()
    if phase == "complete":
        phase = "finish"
    if phase == "resume":
        job["mode"] = "train"
        job["resume"] = True
        job["status"] = "pending"
        return "pending"
    if phase == "finish":
        job["mode"] = "finish"
        job["resume"] = False
        job["status"] = "pending"
        return "pending"
    if phase == "fresh":
        job.pop("result_rel", None)
        job["run_id"] = new_run_id("MSTT", job["dataset_id"])
        visible_dir(job)
        job["run_directory"] = None
        job["mode"] = "train"
        job["resume"] = False
        job["status"] = "pending"
        return "pending"
    if phase == "absent":
        job["mode"] = "train"
        job["resume"] = False
        job["status"] = "pending"
        return "pending"
    job["failure_reason"] = str(verdict.get("reason") or phase)
    job["status"] = "failed"
    return "failed"


def launch(job: dict, gpu: int) -> subprocess.Popen:
    log_dir = OPS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"adaptive0_{job['frequency']}_{job['attempt'] + 1}.log"
    if job.get("mode") == "finish":
        directory = str(job.get("run_directory") or "")
        if not directory:
            raise RuntimeError(f"{job['job_key']} has a finish phase without a run directory")
        command = [PYTHON, "-m", "MSTT.finish_run", "--run-dir", directory, "--device", "cuda:0"]
    else:
        command = [
            PYTHON, str(PROJECT / "MSTT/train.py"),
            "--config", str(PROJECT / job["config"]),
            "--task", job["task"],
            "--penetration", job["penetration"],
            "--dataset-id", job["dataset_id"],
            "--train-sampling-seed", str(job["train_sampling_seed"]),
            "--model-seed", str(job["model_seed"]),
            "--experiment-id", job["experiment_id"],
            "--monitor-enabled", "true",
            "--run-id", job["run_id"], "--result-rel", job["result_rel"],
            "--device", "cuda:0",
        ]
        if job.get("resume"):
            directory = Path(str(job.get("run_directory") or ""))
            checkpoint = directory / "last_checkpoint.pt"
            if not checkpoint.is_file():
                raise RuntimeError(f"{job['job_key']} was marked resume without last_checkpoint.pt")
            command.extend(["--resume", str(checkpoint)])
    env = dict(os.environ)
    env.setdefault("TRAFFICFLOW_BATCH_ID", "mstt_temporal_mix_e_adaptive0")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "4"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] gpu={gpu} cmd={' '.join(command)}\n")
    handle.flush()
    process = subprocess.Popen(
        command, cwd=str(PROJECT), env=env, stdout=handle, stderr=subprocess.STDOUT,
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


def release_lease(leases: dict[str, GpuLease], job_key: str) -> None:
    lease = leases.pop(job_key, None)
    if lease is not None:
        lease.release()


def mark_finished(job: dict, exit_code: int | None, leases: dict[str, GpuLease]) -> None:
    release_lease(leases, job["job_key"])
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    job["pid"] = None
    job["gpu"] = None
    job["gpu_uuid"] = None
    done, reason = completion(job)
    if exit_code in (0, None) and done:
        job["status"] = "completed"
        job["failure_reason"] = None
        log_line(f"completed {job['job_key']}")
        return
    job["failure_reason"] = reason
    job["status"] = "retry_pending" if int(job["attempt"]) < MAX_ATTEMPTS else "failed"
    log_line(f"{job['status']} {job['job_key']} exit={exit_code} {reason}")


def write_status(state: dict) -> None:
    rows = []
    for job in state["jobs"]:
        rows.append({
            "frequency": job["frequency"],
            "dataset_id": job["dataset_id"],
            "experiment_id": job["experiment_id"],
            "status": job["status"],
            "gpu": job.get("gpu"),
            "pid": job.get("pid"),
            "attempt": job.get("attempt"),
            "run_id": job["run_id"],
            "run_directory": job.get("run_directory"),
            "log": job.get("log"),
            "failure_reason": job.get("failure_reason"),
        })
    atomic_write(OPS / "status.json", {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "jobs": rows})


def owns(job: dict) -> bool:
    pid = job.get("pid")
    if not pid_alive(pid):
        return False
    text = cmdline(int(pid))
    if "MSTT/train.py" in text:
        return str(job["run_id"]) in text and str(job["dataset_id"]) in text
    if "MSTT.finish_run" in text or "MSTT/finish_run.py" in text:
        directory = str(job.get("run_directory") or "")
        return bool(directory) and directory in text
    return False


def main() -> int:
    args = parse_args()
    if int(args.poll_seconds) < 1:
        raise SystemExit("--poll-seconds must be positive")
    plan = load_plan()
    specs = plan["parsed_jobs"]
    OPS.mkdir(parents=True, exist_ok=True)
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another temporal-mix E Adaptive0 scheduler holds the lock", file=sys.stderr)
        return 1
    try:
        cards = query_gpus()
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"nvidia-smi failed before the queue started: {exc}", file=sys.stderr)
        return 1
    requested = [int(item) for item in str(args.gpus).split(",") if item != ""]
    allowed = requested or sorted(cards)
    unknown = [index for index in allowed if index not in cards]
    if unknown:
        print(f"requested GPUs are not visible: {unknown}", file=sys.stderr)
        return 1
    state = load_state(allowed, specs)
    atomic_write(OPS / "plan.json", {
        "jobs": specs,
        "gpus": allowed,
        "exclusive_gpu": True,
        "max_attempts": MAX_ATTEMPTS,
    })
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    running: dict[str, subprocess.Popen] = {}
    leases: dict[str, GpuLease] = {}
    for job in state["jobs"]:
        if job["status"] == "running" and owns(job):
            uuid = str(job.get("gpu_uuid") or "")
            if uuid:
                try:
                    leases[job["job_key"]] = GpuLease(uuid, {"job_key": job["job_key"], "pid": job.get("pid")})
                except OSError:
                    log_line(f"adopt {job['job_key']} without a new GPU lock; uuid {uuid} is busy")
            log_line(f"adopt {job['job_key']} pid={job['pid']} gpu={job.get('gpu')}")
            continue
        if job["status"] == "running":
            mark_finished(job, job.get("exit_code"), leases)
        if job["status"] == "failed" and int(job.get("attempt") or 0) >= MAX_ATTEMPTS:
            continue
        if job["status"] in {"pending", "retry_pending"}:
            outcome = prepare(job)
            if outcome == "completed":
                log_line(f"already complete {job['job_key']} {job.get('run_directory')}")
    log_line(f"scheduler pid={os.getpid()} gpus={allowed} jobs={[job['frequency'] for job in specs]}")
    stop_logged = False
    while True:
        stop_new = (OPS / "STOP").is_file()
        if stop_new and not stop_logged:
            log_line("STOP file present; not launching new jobs")
        stop_logged = stop_new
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
            mark_finished(job, int(code), leases)
            del running[key]
        for job in state["jobs"]:
            if job["status"] != "retry_pending":
                continue
            if int(job.get("attempt") or 0) >= MAX_ATTEMPTS:
                job["status"] = "failed"
                continue
            outcome = prepare(job)
            if outcome == "completed":
                log_line(f"already complete {job['job_key']} {job.get('run_directory')}")
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(
            int(job["gpu"]) for job in state["jobs"]
            if job["status"] == "running" and job.get("gpu") is not None
        )
        for job in state["jobs"]:
            if stop_new or job["status"] != "pending":
                continue
            done = published_complete(job)
            if done is not None:
                job["status"] = "completed"
                job["run_directory"] = done.as_posix()
                log_line(f"already complete {job['job_key']}")
                continue
            free = [index for index in allowed if index in cards and index not in occupied]
            if not free:
                log_line(f"no free GPU among {allowed}; waiting")
                break
            gpu = free[0]
            try:
                fresh = query_gpus()
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                log_line(f"nvidia-smi failed before launch ({exc})")
                break
            if gpu not in fresh or fresh[gpu]["pids"]:
                occupied.add(gpu)
                log_line(f"gpu {gpu} became occupied before launch; skipping")
                continue
            try:
                lease = GpuLease(fresh[gpu]["uuid"], {"job_key": job["job_key"], "frequency": job["frequency"]})
            except OSError:
                occupied.add(gpu)
                log_line(f"gpu {gpu} uuid lock is held; skipping")
                continue
            try:
                process = launch(job, gpu)
            except Exception as exc:  # noqa: BLE001
                lease.release()
                job["attempt"] = int(job["attempt"]) + 1
                job["status"] = "retry_pending" if int(job["attempt"]) < MAX_ATTEMPTS else "failed"
                job["failure_reason"] = str(exc)
                log_line(f"{job['status']} {job['job_key']} {exc}")
                continue
            time.sleep(2)
            try:
                confirm = query_gpus()
            except (OSError, subprocess.CalledProcessError, RuntimeError):
                confirm = fresh
            foreign = {
                pid for pid in confirm.get(gpu, {}).get("pids", set())
                if not descendant_of(int(pid), int(process.pid))
            }
            if foreign or process.poll() is not None:
                stop_own_process(int(process.pid))
                handle = job.pop("_handle", None)
                if handle is not None:
                    handle.close()
                lease.release()
                job["attempt"] = int(job["attempt"]) + 1
                job["status"] = "retry_pending" if int(job["attempt"]) < MAX_ATTEMPTS else "failed"
                job["failure_reason"] = f"gpu {gpu} occupied by {sorted(foreign)}" if foreign else "process exited immediately"
                log_line(job["failure_reason"])
                continue
            job["status"] = "running"
            job["attempt"] = int(job["attempt"]) + 1
            job["gpu"] = gpu
            job["gpu_uuid"] = fresh[gpu]["uuid"]
            job["pid"] = int(process.pid)
            job["start_time"] = job["start_time"] or time.strftime("%Y-%m-%dT%H:%M:%S")
            running[job["job_key"]] = process
            leases[job["job_key"]] = lease
            occupied.add(gpu)
            log_line(f"started {job['job_key']} gpu={gpu} pid={process.pid} run_id={job['run_id']}")
        public = [{key: value for key, value in job.items() if key != "_handle"} for job in state["jobs"]]
        atomic_write(OPS / "state.json", {"gpus": allowed, "jobs": public, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        write_status({"jobs": public})
        if not any(job["status"] in {"pending", "running", "retry_pending"} for job in state["jobs"]):
            log_line("queue drained")
            return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
