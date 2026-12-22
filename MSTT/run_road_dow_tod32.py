"""Schedule the four RoadDowTod32 trainings, their audit work items, and the Chinese report.

Experiment ``state_aux_gate_road_dow_tod32_projected_all_monitor``: the Adaptive32 D model whose last 32 channels
come from a free ``[2016 week slots, N, 32]`` table instead of ``[12 relative positions, N, 32]``. One formal
training per frequency (30 min, 1 h, 2 h, day; ``p5_p15``, model seed 42, train sampling seed 42), one physical GPU
each, ``cuda:0`` inside the process.

Coordination reuses ``MSTT/run_id_joint.py`` (per-UUID launch lock under ``operations/gpu_uuid_locks``, the
nvidia-smi idle check done twice, the older-queue yield rule, ``STOP``). Nothing here signals another queue's process.

Audit work items are planned by ``analysis/mstt_road_dow_tod32/plan.py`` (re-imported when the file changes). An item
has a key (frequency, checkpoint sha256 prefix, stage, intervention), a kind (``gpu`` or ``cpu``), dependencies, an argv
and a completion marker. Hot-updatable limits live in ``limits.json`` (defaults below, printed at start and on change).
A card is never reserved: every limit is an upper bound and all applicable limits must hold before a dispatch.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root, new_run_id, output_root  # noqa: E402
from task_runtime import LazyPath  # noqa: E402
from MSTT import run_id_joint as J  # noqa: E402

OPS_NAME = "mstt_road_dow_tod32"
OPS = J.OPS_ROOT / OPS_NAME
# run_id_joint's launch helpers read these module globals; point them at this queue.
J.OPS_NAME = OPS_NAME
J.OPS = OPS

PYTHON = sys.executable
CONFIG = PROJECT_ROOT / "MSTT/configs/road_dow_tod/road_dow_tod32.json"
EXPERIMENT = "state_aux_gate_road_dow_tod32_projected_all_monitor"
CONTROL_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
AUDIT_PACKAGE = "analysis.mstt_road_dow_tod32"
AUDIT_DIR = PROJECT_ROOT / "analysis/mstt_road_dow_tod32"
from experiment_archive import scratch
AUDIT_DATA = LazyPath(lambda: scratch(OPS_NAME) / "products")
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
DEFAULT_LIMITS = {
    "train_plus_gpu_audit": 4,
    "gpu_audit": 4,
    "gpu_shards_per_logical_task": 1,
    "static_decomposition": 2,
    "semantic_statistics": 2,
    "frozen_replay": 4,
    "cpu_audit_total": 2,
    "cpu_shards_per_logical_task": 1,
    "blas_threads_per_worker": 2,
}
STAGE_LIMIT = {"static": "static_decomposition", "semantic": "semantic_statistics", "replay": "frozen_replay"}
MAX_ATTEMPTS = 2
TRAIN_THREADS = 4
STRUCTURE_MARKERS = ("road_dow_tod", "ReimplementationError: road_dow_tod")
RUNNING = "running"
WAITING = {"queued", "retry_queued"}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


log_line = J.log_line
atomic_write = J.atomic_write
read_json = J.read_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoadDowTod32 four-GPU queue.")
    parser.add_argument("--gpus", default="0,1,5,6")
    parser.add_argument("--poll-seconds", type=int, default=20)
    return parser.parse_args()


# ------------------------------------------------------------------ limits
def limits() -> dict:
    stored = read_json(OPS / "limits.json")
    result = dict(DEFAULT_LIMITS)
    for key in DEFAULT_LIMITS:
        if key in stored:
            try:
                result[key] = max(0, int(stored[key]))
            except (TypeError, ValueError):
                pass
    return result


# ------------------------------------------------------------------ jobs
def build_jobs() -> list[dict]:
    jobs = []
    for frequency, dataset_id in DATASETS:
        jobs.append({
            "job_key": f"{EXPERIMENT}|{dataset_id}|42|42",
            "frequency": frequency, "dataset_id": dataset_id, "experiment_id": EXPERIMENT,
            "config": CONFIG.as_posix(), "config_sha256": J.sha256_file(CONFIG),
            "model_seed": 42, "train_sampling_seed": 42, "penetration": "p5_p15",
        })
    return jobs


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update({
        "run_id": new_run_id("MSTT", spec["dataset_id"]),
        "train_status": "queued", "wait_reason": None, "gpu": None, "gpu_uuid": None, "pid": None,
        "train_attempt": 0, "resume": False, "start_time": None, "end_time": None, "exit_code": None,
        "run_directory": None, "failure_reason": None, "train_log": None, "command": None,
        "first_step": "not_started", "first_step_detail": None, "completion": None,
    })
    return job


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs = build_jobs()
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs], "tasks": []}
    stored = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in stored.get("jobs", [])}
    jobs = []
    for spec in specs:
        current = known.get(spec["job_key"])
        if current is None:
            jobs.append(empty_job(spec))
        else:
            for key in ("config", "config_sha256", "frequency", "dataset_id", "experiment_id"):
                current[key] = spec[key]
            jobs.append(current)
    return {"gpus": allowed, "jobs": jobs, "tasks": stored.get("tasks", [])}


from data_root import training_glob


def locate_run(job: dict) -> Path | None:
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/{job['run_id']}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def verify_run(job: dict, path: Path) -> tuple[bool, str]:
    from MSTT.trainer import run_is_complete

    path = Path(path)
    if not run_is_complete(path):
        return False, "run directory is not a finished format-2 result"
    saved = read_json(path / "resolved_config.json")
    model = saved.get("model_config") if isinstance(saved.get("model_config"), dict) else {}
    if str(saved.get("experiment_id")) != job["experiment_id"]:
        return False, "experiment id differs"
    if str(model.get("adaptive_embedding_index_mode")) != "road_dow_tod":
        return False, "saved adaptive index mode is not road_dow_tod"
    if int(model.get("d_model", 0)) != 96 or int(model.get("ffn_hidden_dim", 0)) != 176:
        return False, "saved d_model or ffn width differs"
    if str(saved.get("dataset_id")) != job["dataset_id"]:
        return False, "dataset id differs"
    root = path / "monitoring/road_dow_tod"
    log_path = root / "lookup_epoch_log.jsonl"
    rows = []
    if log_path.is_file():
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({int(row["epoch"]) for row in rows}) != 100:
        return False, f"lookup log has {len(rows)} rows, expected 100 epochs"
    if not (root / "first_batch.json").is_file() or not (root / "final.json").is_file():
        return False, "first_batch.json or final.json is missing"
    return True, "complete" + ("" if all(row.get("status") == "ok" for row in rows) else " (lookup reconciliation has mismatches)")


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


def prepare_retry(job: dict) -> None:
    directory = locate_run(job)
    checkpoint = None if directory is None else directory / "last_checkpoint.pt"
    job["resume"] = bool(checkpoint is not None and checkpoint.is_file())
    if not job["resume"]:
        job["run_id"] = new_run_id("MSTT", job["dataset_id"])
    job["train_status"] = "queued"
    job["wait_reason"] = "retry after a failed attempt"


def note_train_finished(job: dict, exit_code: int | None) -> None:
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["pid"] = None
    job["gpu"] = None
    directory = locate_run(job)
    if directory is not None:
        job["run_directory"] = directory.as_posix()
    done, why = (False, "run directory is missing") if directory is None else verify_run(job, directory)
    if done and exit_code in (0, None):
        job["train_status"] = "completed"
        job["end_time"] = now()
        job["failure_reason"] = None
        job["wait_reason"] = None
        job["completion"] = {"verified": True, "checked_at": now(), "detail": why}
        checkpoint = Path(job["run_directory"]) / "best_checkpoint.pt"
        job["selected_checkpoint"] = checkpoint.as_posix()
        job["selected_checkpoint_sha256"] = J.sha256_file(checkpoint)
        log_line(f"train completed {job['job_key']} {job['run_directory']} {why}")
        return
    job["failure_reason"] = f"train exit={exit_code}: {why}"
    text = ""
    if job.get("train_log") and Path(job["train_log"]).is_file():
        text = Path(job["train_log"]).read_text(encoding="utf-8", errors="replace")[-12000:]
    structural = next((marker for marker in STRUCTURE_MARKERS if marker in text), None)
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
    """Record the first formal batch (loss, hits, memory) once the run has written it."""
    if job.get("first_step") in {"accepted", "failed"} or job.get("train_status") != RUNNING:
        return
    log_path = job.get("train_log")
    run_dir = locate_run(job)
    if not log_path or not Path(log_path).is_file() or run_dir is None:
        return
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    first = read_json(run_dir / "monitoring/road_dow_tod/first_batch.json")
    marker = [line for line in text.splitlines() if "first_step loss=" in line]
    if not first or not marker:
        return
    detail = {"checked_at": now(), "first_step_line": marker[-1], "first_batch": first,
              "gpu": job.get("gpu"), "gpu_uuid": job.get("gpu_uuid"), "pid": job.get("pid")}
    problems = []
    loss = first.get("loss")
    if not isinstance(loss, (int, float)) or loss != loss or abs(loss) == float("inf"):
        problems.append("loss is not finite")
    if not first.get("hit_rows") or not first.get("in_optimizer_decay_group"):
        problems.append("table not hit or not in the optimizer")
    try:
        cards = J.query_gpus()
        detail["gpu_memory_used_mib_at_first_step"] = cards[int(job["gpu"])]["memory_used"]
    except Exception as exc:  # noqa: BLE001
        detail["gpu_memory_error"] = str(exc)
    job["first_step"] = "failed" if problems else "accepted"
    job["first_step_detail"] = {"status": job["first_step"], "problems": problems, "loss": loss,
                                "gpu_memory_used": detail.get("gpu_memory_used_mib_at_first_step")}
    detail["problems"] = problems
    atomic_write(OPS / "acceptance" / f"{job['frequency']}_first_step.json", detail)
    log_line(f"first step {job['first_step']} {job['job_key']} loss={loss} gpu={job.get('gpu')} problems={problems}")


# ------------------------------------------------------------------ audit planning
_planner = {"module": None, "mtime": None}


def planner():
    path = AUDIT_DIR / "plan.py"
    if not path.is_file():
        return None
    stamp = path.stat().st_mtime
    try:
        if _planner["module"] is None:
            _planner["module"] = importlib.import_module(f"{AUDIT_PACKAGE}.plan")
        elif _planner["mtime"] != stamp:
            _planner["module"] = importlib.reload(_planner["module"])
        _planner["mtime"] = stamp
    except Exception as exc:  # noqa: BLE001
        log_line(f"audit planner import failed: {exc}")
        return None
    return _planner["module"]


def refresh_tasks(state: dict) -> None:
    module = planner()
    if module is None:
        return
    known = {task["key"]: task for task in state["tasks"]}
    for job in state["jobs"]:
        if job["train_status"] != "completed":
            continue
        try:
            planned = module.plan(job["frequency"], job["run_directory"], job["selected_checkpoint_sha256"],
                                  AUDIT_DATA.as_posix(), PYTHON)
        except Exception as exc:  # noqa: BLE001
            log_line(f"audit plan failed for {job['frequency']}: {exc}")
            continue
        for item in planned:
            current = known.get(item["key"])
            if current is None:
                current = {**item, "status": "queued", "attempt": 0, "pid": None, "gpu": None, "gpu_uuid": None,
                           "wait_reason": None, "log": None, "exit_code": None, "failure_reason": None,
                           "start_time": None, "end_time": None, "frequency": job["frequency"]}
                state["tasks"].append(current)
                known[item["key"]] = current
            else:
                current.update({k: item[k] for k in ("argv", "needs_tasks", "marker", "stage", "kind")})
            if current["status"] in {"queued", "retry_queued", "blocked"} and marker_done(current):
                current["status"] = "completed"
                current["wait_reason"] = None


def marker_done(task: dict) -> bool:
    return read_json(Path(task["marker"])).get("status") == "complete"


# ------------------------------------------------------------------ dispatch helpers
def task_log_path(task: dict) -> Path:
    safe = task["key"].replace("|", "__").replace("/", "_")
    return OPS / "logs" / "audit" / f"{safe}.log"


def spawn_task(task: dict, gpu: int | None, threads: int):
    log_path = task_log_path(task)
    task["log"] = log_path.as_posix()
    process, handle = J.spawn(task["argv"], log_path, gpu, nice=5 if gpu is None else 0, threads=threads)
    return process, handle


def counts(state: dict) -> dict:
    running_tasks = [t for t in state["tasks"] if t["status"] == RUNNING]
    return {
        "train": sum(1 for j in state["jobs"] if j["train_status"] == RUNNING),
        "gpu_audit": sum(1 for t in running_tasks if t["kind"] == "gpu"),
        "cpu_audit": sum(1 for t in running_tasks if t["kind"] == "cpu"),
        "stage": {s: sum(1 for t in running_tasks if t["stage"] == s) for s in STAGE_LIMIT},
    }


def dependency_state(task: dict, state: dict) -> tuple[str, str]:
    by_key = {t["key"]: t for t in state["tasks"]}
    for key in task.get("needs_tasks") or []:
        other = by_key.get(key)
        if other is None:
            return "blocked", f"waiting for {key} to be planned"
        if other["status"] == "failed":
            return "failed", f"dependency {key} failed"
        if other["status"] != "completed":
            return "blocked", f"waiting for {key} ({other['status']})"
    return "ready", ""


def finish_task(task: dict, code: int | None) -> None:
    task["exit_code"] = None if code is None else int(code)
    task["pid"], gpu = None, task.get("gpu")
    task["gpu"] = None
    task["end_time"] = now()
    if marker_done(task):
        task["status"] = "completed"
        task["failure_reason"] = None
        log_line(f"audit completed {task['key']}")
        return
    task["failure_reason"] = f"exit={code}; marker not complete (gpu was {gpu})"
    task["status"] = "retry_queued" if int(task["attempt"]) < MAX_ATTEMPTS else "failed"
    log_line(f"audit {task['status']} {task['key']} {task['failure_reason']}")


def pending_training(state: dict) -> bool:
    return any(j["train_status"] in WAITING for j in state["jobs"])


def write_status(state: dict, extra: dict) -> None:
    jobs = [{k: job.get(k) for k in (
        "frequency", "dataset_id", "experiment_id", "train_status", "gpu", "pid", "train_attempt", "run_id",
        "run_directory", "wait_reason", "failure_reason", "first_step", "first_step_detail", "completion",
        "selected_checkpoint_sha256")} for job in state["jobs"]]
    summary: dict = {}
    for task in state["tasks"]:
        summary.setdefault(task["stage"], {}).setdefault(task["status"], 0)
        summary[task["stage"]][task["status"]] += 1
    atomic_write(OPS / "status.json", {"updated_at": now(), "jobs": jobs, "audit_summary": summary, **extra})


def save_state(state: dict, allowed: list[int], extra: dict) -> None:
    atomic_write(OPS / "state.json", {
        "gpus": allowed, "jobs": J.public(state["jobs"]), "tasks": J.public(state["tasks"]),
        "updated_at": now(), **extra,
    })


def maybe_report(state: dict) -> None:
    if not all(j["train_status"] == "completed" for j in state["jobs"]):
        return
    module = planner()
    if module is None or not hasattr(module, "report_command"):
        return
    if any(t["status"] not in {"completed", "failed"} for t in state["tasks"]):
        return
    pid_path = OPS / "report.pid"
    if pid_path.is_file() and J.pid_alive(pid_path.read_text(encoding="utf-8").strip() or 0):
        return
    marker = AUDIT_DATA / "markers" / "report.done.json"
    if read_json(marker).get("status") == "complete":
        return
    command = module.report_command(AUDIT_DATA.as_posix(), PYTHON)
    log_path = OPS / "logs" / "audit" / "report.log"
    process, _handle = J.spawn(command, log_path, None, nice=5, threads=int(limits()["blas_threads_per_worker"]))
    pid_path.write_text(str(process.pid), encoding="utf-8")
    log_line(f"started report pid={process.pid}")


def main() -> int:
    import fcntl

    args = parse_args()
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another RoadDowTod32 scheduler holds the lock", file=sys.stderr)
        return 1
    state = load_state(allowed)
    atomic_write(OPS / "plan.json", {"jobs": build_jobs(), "gpus": allowed, "exclusive_gpu": True,
                                     "limits": limits(), "control_experiment": CONTROL_EXPERIMENT})
    if not (OPS / "limits.json").is_file():
        atomic_write(OPS / "limits.json", DEFAULT_LIMITS)
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    my_start = J.proc_start_ticks(os.getpid())
    running_handles: dict[str, tuple] = {}
    for job in state["jobs"]:
        if job["train_status"] == RUNNING and not J.pid_alive(job.get("pid")):
            note_train_finished(job, job.get("exit_code"))
        elif job["train_status"] == RUNNING:
            log_line(f"adopt training {job['job_key']} pid={job['pid']} gpu={job['gpu']}")
    for task in state["tasks"]:
        if task["status"] == RUNNING and not J.pid_alive(task.get("pid")):
            finish_task(task, None)
        elif task["status"] == RUNNING:
            log_line(f"adopt audit {task['key']} pid={task['pid']} gpu={task.get('gpu')}")
    last_limits = None
    log_line(f"scheduler pid={os.getpid()} jobs=4 gpus={allowed} limits={json.dumps(limits())}")
    while True:
        current = limits()
        if current != last_limits:
            log_line(f"effective limits {json.dumps(current)}")
            atomic_write(OPS / "effective_limits.json", {"updated_at": now(), **current})
            last_limits = current
        if (OPS / "STOP_FORCE").is_file():
            log_line("STOP_FORCE present; stopping this queue's processes")
            for item in list(state["jobs"]) + list(state["tasks"]):
                status = item.get("train_status", item.get("status"))
                if status == RUNNING and item.get("pid"):
                    J.stop_own_process(int(item["pid"]))
                    if "train_status" in item:
                        item["train_status"] = "queued"
                    else:
                        item["status"] = "retry_queued"
                    item["pid"], item["gpu"] = None, None
            save_state(state, allowed, {})
            return 0
        try:
            cards = J.query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
        # reap finished children
        for job in state["jobs"]:
            if job["train_status"] != RUNNING:
                continue
            entry = running_handles.get(job["job_key"])
            if entry is not None:
                code = entry[0].poll()
                if code is None:
                    continue
                entry[1].close()
                running_handles.pop(job["job_key"], None)
                note_train_finished(job, int(code))
            elif not J.pid_alive(job.get("pid")):
                note_train_finished(job, None)
        for task in state["tasks"]:
            if task["status"] != RUNNING:
                continue
            entry = running_handles.get(task["key"])
            if entry is not None:
                code = entry[0].poll()
                if code is None:
                    continue
                entry[1].close()
                running_handles.pop(task["key"], None)
                finish_task(task, int(code))
            elif not J.pid_alive(task.get("pid")):
                finish_task(task, None)
        for job in state["jobs"]:
            check_first_step(job)
            if job["train_status"] == "retry_queued":
                prepare_retry(job)
        for task in state["tasks"]:
            if task["status"] == "retry_queued":
                task["wait_reason"] = "retry after a failed attempt"
        refresh_tasks(state)
        stop = (OPS / "STOP").is_file()
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(int(item["gpu"]) for item in list(state["jobs"]) + list(state["tasks"])
                        if item.get("gpu") is not None and item.get("train_status", item.get("status")) == RUNNING)
        used = counts(state)
        hold, _waiting = J.older_queue_hold(my_start)
        # 1) trainings first
        if not stop:
            for job in state["jobs"]:
                if job["train_status"] not in WAITING:
                    continue
                if used["train"] + used["gpu_audit"] >= current["train_plus_gpu_audit"]:
                    job["wait_reason"] = f"train+gpu_audit limit {current['train_plus_gpu_audit']} reached"
                    continue
                free = [index for index in allowed if index in cards and index not in occupied]
                if not free:
                    job["wait_reason"] = f"no idle GPU among {allowed}: compute pids " + json.dumps(
                        {i: sorted(cards[i]["pids"]) for i in allowed if i in cards and cards[i]["pids"]})
                    continue
                if hold is not None:
                    job["wait_reason"] = hold
                    continue
                gpu = free[0]
                job["train_attempt"] = int(job["train_attempt"]) + 1
                job["command"] = train_command(job)
                job["train_log"] = (OPS / "logs" / f"train_{job['frequency']}_{job['train_attempt']}.log").as_posix()
                result = J.launch_on_gpu(job, gpu, cards, job["command"], Path(job["train_log"]), job["job_key"], my_start)
                if result is None or result == "withdrawn":
                    job["train_attempt"] = int(job["train_attempt"]) - 1
                    occupied.add(gpu)
                    continue
                process, handle = result
                running_handles[job["job_key"]] = (process, handle)
                job.update({"train_status": RUNNING, "gpu": gpu, "gpu_uuid": cards[gpu]["uuid"], "pid": int(process.pid),
                            "wait_reason": None, "start_time": job["start_time"] or now(), "first_step": "not_started"})
                occupied.add(gpu)
                used["train"] += 1
                log_line(f"started training {job['frequency']} gpu={gpu} pid={process.pid} run_id={job['run_id']} "
                         f"argv={json.dumps(job['command'])}")
        # 2) audit work items
        threads = int(current["blas_threads_per_worker"])
        for task in state["tasks"]:
            if task["status"] in {"completed", "failed", RUNNING}:
                continue
            dependency, why = dependency_state(task, state)
            if dependency == "failed":
                task["status"], task["failure_reason"] = "failed", why
                continue
            if dependency == "blocked":
                task["status"], task["wait_reason"] = "blocked", why
                continue
            if task["status"] == "blocked":
                task["status"] = "queued"
            if stop:
                task["wait_reason"] = "paused by STOP"
                continue
            limit_name = STAGE_LIMIT[task["stage"]]
            if used["stage"][task["stage"]] >= current[limit_name]:
                task["wait_reason"] = f"{limit_name} limit {current[limit_name]} reached"
                continue
            if task["kind"] == "cpu":
                if used["cpu_audit"] >= current["cpu_audit_total"]:
                    task["wait_reason"] = f"cpu_audit_total {current['cpu_audit_total']} reached"
                    continue
                process, handle = spawn_task(task, None, threads)
                gpu = None
            else:
                if used["train"] + used["gpu_audit"] >= current["train_plus_gpu_audit"] or used["gpu_audit"] >= current["gpu_audit"]:
                    task["wait_reason"] = "GPU worker limits reached"
                    continue
                if any(j["train_status"] in WAITING for j in state["jobs"]):
                    task["wait_reason"] = "a training is still waiting for a card"
                    continue
                free = [index for index in allowed if index in cards and index not in occupied]
                if not free:
                    task["wait_reason"] = "no idle GPU"
                    continue
                if hold is not None:
                    task["wait_reason"] = hold
                    continue
                gpu = free[0]
                result = J.launch_on_gpu(task, gpu, cards, task["argv"], task_log_path(task), task["key"], my_start)
                if result is None or result == "withdrawn":
                    occupied.add(gpu)
                    continue
                process, handle = result
                task["log"] = task_log_path(task).as_posix()
                task["gpu_uuid"] = cards[gpu]["uuid"]
                occupied.add(gpu)
            running_handles[task["key"]] = (process, handle)
            task.update({"status": RUNNING, "pid": int(process.pid), "gpu": gpu, "attempt": int(task["attempt"]) + 1,
                         "start_time": now(), "wait_reason": None})
            used["gpu_audit" if task["kind"] == "gpu" else "cpu_audit"] += 1
            used["stage"][task["stage"]] += 1
            log_line(f"started audit {task['key']} kind={task['kind']} gpu={gpu} pid={process.pid}")
        maybe_report(state)
        extra = {"limits": current, "stop": stop, "older_queue_hold": hold}
        save_state(state, allowed, extra)
        write_status(state, extra)
        done = all(j["train_status"] in {"completed", "failed"} for j in state["jobs"]) and all(
            t["status"] in {"completed", "failed"} for t in state["tasks"])
        if done and read_json(AUDIT_DATA / "markers" / "report.done.json").get("status") == "complete":
            log_line("queue drained")
            return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
