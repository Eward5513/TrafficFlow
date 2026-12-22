"""Schedule week-id and road-id pretraining, then cluster and frozen evaluation.

`--batch ffn64` is the first round (FFN64, single-K audit). `--batch ffn96` is the
second round: FFN96 configs, its own operations directory, multi-K clustering and
multi-K frozen replacement. A batch never reads another batch's runs or audits.

The eight trainings are independent. A free GPU starts the next training; a
finished training releases the card before its CPU clustering begins. Frozen
inference uses the same one-card rule and waits until no training job is still
waiting for a GPU. This queue does not signal or stop any other queue.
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
from task_runtime import LazyPath, control_dir  # noqa: E402

BASELINE = PROJECT_ROOT / "MSTT/configs/adaptive_capacity_heterogeneity/adaptive32.json"
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
OPS_ROOT = LazyPath(control_dir)
PYTHON = sys.executable
CONFIG_DIR = PROJECT_ROOT / "MSTT/configs/id_pretrain"
BATCHES = {
    "ffn64": {
        "ops": "mstt_id_pretrain",
        "audit": "analysis/mstt_id_pretrain",
        "ffn_hidden_dim": 64,
        "suffix": "",
        "cluster_module": "analysis.mstt_id_pretrain.cluster",
        "intervene_module": "analysis.mstt_id_pretrain.intervene",
        "report_module": "analysis.mstt_id_pretrain.report",
    },
    "ffn96": {
        "ops": "mstt_id_pretrain_ffn96",
        "audit": "analysis/mstt_id_pretrain_ffn96",
        "ffn_hidden_dim": 96,
        "suffix": "_ffn96",
        "cluster_module": "analysis.mstt_id_pretrain.cluster_multik",
        "intervene_module": "analysis.mstt_id_pretrain.intervene_multik",
        "report_module": "analysis.mstt_id_pretrain.report_ffn96",
    },
}
# Set by configure(); the first-round values are the defaults so older imports keep working.
BATCH = "ffn64"
OPS = OPS_ROOT / BATCHES[BATCH]["ops"]
AUDIT = PROJECT_ROOT / BATCHES[BATCH]["audit"]
WEEK_CONFIG = CONFIG_DIR / "week16_value32_tsf48.json"
ROAD_CONFIG = CONFIG_DIR / "road16_value32_tsf48.json"
AXES = (
    ("week", "pretrain_week16_value32_tsf48", WEEK_CONFIG),
    ("road", "pretrain_road16_value32_tsf48", ROAD_CONFIG),
)


def configure(batch: str) -> None:
    """Bind every module-level path, config, and experiment id to one batch."""
    global BATCH, OPS, AUDIT, WEEK_CONFIG, ROAD_CONFIG, AXES
    if batch not in BATCHES:
        raise SystemExit(f"unknown batch {batch!r}; choose from {sorted(BATCHES)}")
    spec = BATCHES[batch]
    BATCH = batch
    OPS = OPS_ROOT / spec["ops"]
    AUDIT = PROJECT_ROOT / spec["audit"]
    WEEK_CONFIG = CONFIG_DIR / f"week16_value32_tsf48{spec['suffix']}.json"
    ROAD_CONFIG = CONFIG_DIR / f"road16_value32_tsf48{spec['suffix']}.json"
    AXES = (
        ("week", f"pretrain_week16_value32_tsf48{spec['suffix']}", WEEK_CONFIG),
        ("road", f"pretrain_road16_value32_tsf48{spec['suffix']}", ROAD_CONFIG),
    )


STRUCTURE: dict = {}
ACTIVE = {"pending", "running", "retry_pending"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_jobs() -> list[dict]:
    jobs = []
    for frequency, dataset_id in DATASETS:
        for axis, experiment, config in AXES:
            jobs.append({
                "job_key": f"{experiment}|{dataset_id}|42|42",
                "axis": axis,
                "frequency": frequency,
                "dataset_id": dataset_id,
                "experiment_id": experiment,
                "config": Path(config).as_posix(),
                "config_sha256": sha256_file(config),
                "model_seed": 42,
                "train_sampling_seed": 42,
                "penetration": "p5_p15",
            })
    if len(jobs) != 8 or len({job["job_key"] for job in jobs}) != 8:
        raise RuntimeError("the identity queue must contain 8 distinct jobs")
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule MSTT week/road identity pretraining.")
    parser.add_argument("--batch", choices=sorted(BATCHES), default="ffn64")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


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


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update({
        "run_id": new_run_id("MSTT", spec["dataset_id"]),
        "train_status": "pending",
        "cluster_status": "blocked",
        "intervene_status": "blocked",
        "gpu": None,
        "gpu_uuid": None,
        "pid": None,
        "phase": None,
        "train_attempt": 0,
        "cluster_attempt": 0,
        "intervene_attempt": 0,
        "resume": False,
        "start_time": None,
        "end_time": None,
        "exit_code": None,
        "run_directory": None,
        "failure_reason": None,
        "train_log": None,
        "cluster_log": None,
        "intervene_log": None,
    })
    return job


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs = build_jobs()
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs]}
    state = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in state.get("jobs", [])}
    jobs = []
    for spec in specs:
        current = known.get(spec["job_key"])
        if current is None:
            jobs.append(empty_job(spec))
            continue
        current.update({key: spec[key] for key in spec})
        jobs.append(current)
    return {"gpus": allowed, "jobs": jobs}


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


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def foreign_hold() -> str | None:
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
            status = job.get("status") or job.get("train_status")
            if status in {"pending", "retry_pending", "waiting_for_gpu"}:
                waiting.append(f"{state_path.parent.name}:{job.get('job_key') or job.get('frequency')}:{status}")
    if waiting:
        return "foreign queues still have jobs to launch: " + ", ".join(waiting[:8])
    return None


def artifact_matches(job: dict, path: Path) -> bool:
    """A run belongs to this queue only if its saved config names this experiment, axis, and FFN width."""
    saved = read_json(Path(path) / "resolved_config.json")
    model = saved.get("model_config") if isinstance(saved.get("model_config"), dict) else {}
    axis = str(model.get("pretrain_id_axis") or saved.get("pretrain_id_axis") or "")
    ffn = model.get("ffn_hidden_dim", saved.get("ffn_hidden_dim"))
    if str(saved.get("experiment_id")) != job["experiment_id"] or axis != job["axis"]:
        return False
    if ffn is None or int(ffn) != int(BATCHES[BATCH]["ffn_hidden_dim"]):
        return False
    if BATCH != "ffn64":
        # The second round only trusts runs whose per-epoch lookup reconciliation passed.
        log_path = Path(path) / "monitoring/identity/lookup_epoch_log.jsonl"
        if not log_path.is_file():
            return False
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or any(row.get("status") != "ok" for row in rows):
            return False
    return True


from data_root import training_glob


def locate_run(job: dict) -> Path | None:
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/{job['run_id']}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def finished_elsewhere(job: dict) -> Path | None:
    from MSTT.trainer import run_is_complete

    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/*")
        if "_smoke" not in path.parts and path.is_dir() and run_is_complete(path) and artifact_matches(job, path)
    ]
    return sorted(matches)[-1] if matches else None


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


def launch_process(job: dict, phase: str, command: list[str], gpu: int | None) -> subprocess.Popen:
    log_dir = OPS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    attempt = int(job.get(f"{phase}_attempt") or 0) + 1
    log_path = log_dir / f"{phase}_{job['axis']}_{job['frequency']}_{attempt}.log"
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if gpu is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[name] = "4"
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[name] = "4"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] gpu={gpu} cmd={' '.join(command)}\n")
    handle.flush()
    process = subprocess.Popen(
        command, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    job[f"{phase}_log"] = log_path.as_posix()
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


def cluster_dir(job: dict) -> Path:
    return OPS / "clusters" / job["axis"] / job["frequency"]


def intervene_dir(job: dict) -> Path:
    return OPS / "interventions" / job["axis"] / job["frequency"]


def cluster_ready(job: dict) -> bool:
    manifest = read_json(cluster_dir(job) / "manifest.json")
    checkpoint = None if not job.get("run_directory") else Path(job["run_directory"]) / "best_checkpoint.pt"
    return bool(manifest.get("frozen")) and checkpoint is not None and checkpoint.is_file() and manifest.get("checkpoint_sha256") == sha256_file(checkpoint)


def intervene_ready(job: dict) -> bool:
    manifest = read_json(intervene_dir(job) / "manifest.json")
    checkpoint = None if not job.get("run_directory") else Path(job["run_directory"]) / "best_checkpoint.pt"
    return manifest.get("status") == "complete" and checkpoint is not None and checkpoint.is_file() and manifest.get("checkpoint_sha256") == sha256_file(checkpoint)


def note_train_finished(job: dict, exit_code: int | None) -> None:
    from MSTT.trainer import run_is_complete

    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["pid"] = None
    job["gpu"] = None
    job["phase"] = None
    directory = locate_run(job)
    if directory is not None:
        job["run_directory"] = directory.as_posix()
    done = directory is not None and run_is_complete(directory) and artifact_matches(job, directory)
    if not done:
        other = finished_elsewhere(job)
        if other is not None:
            job["run_directory"] = other.as_posix()
            done = True
    if done and exit_code in (0, None):
        job["train_status"] = "completed"
        job["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        job["failure_reason"] = None
        if job.get("cluster_status") == "blocked":
            job["cluster_status"] = "pending"
        log_line(f"train completed {job['job_key']} {job['run_directory']}")
        return
    job["failure_reason"] = "train exit produced no completed run"
    job["train_status"] = "retry_pending" if int(job.get("train_attempt") or 0) < 2 else "failed"
    log_line(f"train {job['train_status']} {job['job_key']} exit={exit_code}")


def note_cluster_finished(job: dict, exit_code: int | None) -> None:
    job["pid"] = None
    job["phase"] = None
    if cluster_ready(job) and exit_code in (0, None):
        job["cluster_status"] = "completed"
        job["failure_reason"] = None
        if job.get("intervene_status") == "blocked":
            job["intervene_status"] = "pending"
        log_line(f"cluster completed {job['job_key']}")
        return
    job["failure_reason"] = f"cluster exit={exit_code}"
    job["cluster_status"] = "retry_pending" if int(job.get("cluster_attempt") or 0) < 2 else "failed"
    log_line(f"cluster {job['cluster_status']} {job['job_key']}")


def note_intervene_finished(job: dict, exit_code: int | None) -> None:
    job["pid"] = None
    job["gpu"] = None
    job["phase"] = None
    if intervene_ready(job) and exit_code in (0, None):
        job["intervene_status"] = "completed"
        job["failure_reason"] = None
        log_line(f"intervene completed {job['job_key']}")
        return
    job["failure_reason"] = f"intervene exit={exit_code}"
    job["intervene_status"] = "retry_pending" if int(job.get("intervene_attempt") or 0) < 2 else "failed"
    log_line(f"intervene {job['intervene_status']} {job['job_key']}")


def write_status(state: dict) -> None:
    rows = []
    for job in state["jobs"]:
        rows.append({
            "axis": job["axis"],
            "frequency": job["frequency"],
            "dataset_id": job["dataset_id"],
            "experiment_id": job["experiment_id"],
            "train_status": job.get("train_status"),
            "cluster_status": job.get("cluster_status"),
            "intervene_status": job.get("intervene_status"),
            "gpu": job.get("gpu"),
            "pid": job.get("pid"),
            "run_id": job.get("run_id"),
            "config_sha256": job.get("config_sha256"),
            "batch": BATCH,
            "run_directory": job.get("run_directory"),
            "train_log": job.get("train_log"),
            "cluster_log": job.get("cluster_log"),
            "intervene_log": job.get("intervene_log"),
            "failure_reason": job.get("failure_reason"),
            "command": job.get("command"),
        })
    atomic_write(OPS / "status.json", {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "jobs": rows})


def public_jobs(state: dict) -> list[dict]:
    return [{key: value for key, value in job.items() if key != "_handle"} for job in state["jobs"]]


def preflight_manifests() -> dict:
    root = data_root() / "xuancheng26/training_data_3s/datasets"
    report = {}
    for _frequency, dataset_id in DATASETS:
        manifest_path = root / dataset_id / "sampling_seeds/seed_42/flow/window_data/split_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mapping = manifest_path.parent / "node_mapping.csv"
        data_rows = sum(1 for line in mapping.open(encoding="utf-8") if line.strip()) - 1
        report[dataset_id] = {
            "num_nodes": manifest.get("num_nodes"),
            "samples_per_day": manifest.get("samples_per_day"),
            "train_days": len(manifest.get("train") or []),
            "node_mapping_data_rows": data_rows,
        }
        if manifest.get("num_nodes") != 1406 or data_rows != 1406 or manifest.get("samples_per_day") != 277:
            raise SystemExit(f"{dataset_id} mapping/window shape is {report[dataset_id]}; not padding a row")
    return report


def verify(allowed: list[int]) -> dict:
    from MSTT.identity_runtime import verify_identity_pair

    structure = verify_identity_pair(WEEK_CONFIG, ROAD_CONFIG, BASELINE)
    structure["manifests"] = preflight_manifests()
    structure["commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), check=True, capture_output=True, text=True,
    ).stdout.strip()
    OPS.mkdir(parents=True, exist_ok=True)
    atomic_write(OPS / "structure_check.json", structure)
    log_line(
        f"parameters week={structure['week_parameters']} road={structure['road_parameters']} "
        f"difference={structure['parameter_difference']} shared_init={structure['shared_init']}"
    )
    return structure


def adopt_running(state: dict) -> None:
    for job in state["jobs"]:
        existing = finished_elsewhere(job)
        if existing is not None and job.get("train_status") != "running":
            job["train_status"] = "completed"
            job["run_directory"] = existing.as_posix()
            if job.get("cluster_status") == "blocked":
                job["cluster_status"] = "pending"
            log_line(f"already complete {job['job_key']} {existing}")
        if job.get("train_status") == "running" and not pid_alive(job.get("pid")):
            note_train_finished(job, job.get("exit_code"))
        elif job.get("train_status") == "running":
            log_line(f"adopt train {job['job_key']} pid={job['pid']} gpu={job['gpu']}")
        if job.get("cluster_status") == "running" and not pid_alive(job.get("pid")):
            note_cluster_finished(job, job.get("exit_code"))
        if job.get("intervene_status") == "running" and not pid_alive(job.get("pid")):
            note_intervene_finished(job, job.get("exit_code"))
        if job.get("train_status") == "completed" and cluster_ready(job) and job.get("cluster_status") != "running":
            job["cluster_status"] = "completed"
            if job.get("intervene_status") == "blocked":
                job["intervene_status"] = "pending"
        if job.get("cluster_status") == "completed" and intervene_ready(job):
            job["intervene_status"] = "completed"


def reclaim(process_key: str, process: subprocess.Popen, state: dict, running: dict) -> None:
    phase, job_key = process_key.split(":", 1)
    job = next(item for item in state["jobs"] if item["job_key"] == job_key)
    handle = job.pop("_handle", None)
    if handle is not None:
        handle.close()
    code = int(process.returncode)
    if phase == "train":
        note_train_finished(job, code)
    elif phase == "cluster":
        note_cluster_finished(job, code)
    else:
        note_intervene_finished(job, code)
    del running[process_key]


def prepare_retry(job: dict, phase: str) -> None:
    if phase == "train":
        directory = locate_run(job)
        checkpoint = None if directory is None else directory / "last_checkpoint.pt"
        job["resume"] = bool(checkpoint is not None and checkpoint.is_file())
        if not job["resume"]:
            job["run_id"] = new_run_id("MSTT", job["dataset_id"])
        job["train_status"] = "pending"
    elif phase == "cluster":
        job["cluster_status"] = "pending"
    else:
        job["intervene_status"] = "pending"


def start_gpu_job(job: dict, phase: str, gpu: int, state_cards: dict) -> subprocess.Popen | None:
    if phase == "train":
        command = train_command(job)
    else:
        if not job.get("run_directory"):
            return None
        command = [
            PYTHON, "-m", BATCHES[BATCH]["intervene_module"],
            "--run-dir", job["run_directory"],
            "--cluster-dir", cluster_dir(job).as_posix(),
            "--output-dir", intervene_dir(job).as_posix(),
            "--device", "cuda:0",
        ]
    process = launch_process(job, phase, command, gpu)
    time.sleep(2)
    try:
        confirm = query_gpus()
    except (OSError, subprocess.CalledProcessError, RuntimeError):
        confirm = state_cards
    foreign = {pid for pid in confirm.get(gpu, {}).get("pids", set()) if not descendant_of(int(pid), int(process.pid))}
    if foreign or foreign_hold() is not None:
        stop_own_process(int(process.pid))
        handle = job.pop("_handle", None)
        if handle is not None:
            handle.close()
        job[f"{phase}_attempt"] = int(job.get(f"{phase}_attempt") or 0) + 1
        job[f"{phase}_status"] = "retry_pending"
        job["failure_reason"] = f"withdrew from gpu {gpu}; foreign pids {sorted(foreign)}"
        log_line(job["failure_reason"])
        return None
    job[f"{phase}_status"] = "running"
    job[f"{phase}_attempt"] = int(job.get(f"{phase}_attempt") or 0) + 1
    job["phase"] = phase
    job["gpu"] = gpu
    job["gpu_uuid"] = state_cards[gpu]["uuid"]
    job["pid"] = int(process.pid)
    job["start_time"] = job.get("start_time") or time.strftime("%Y-%m-%dT%H:%M:%S")
    log_line(f"started {phase} {job['job_key']} gpu={gpu} pid={process.pid} run_id={job['run_id']}")
    with (OPS / "launch_records.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "phase": phase,
            "batch": BATCH,
            "axis": job["axis"],
            "frequency": job["frequency"],
            "dataset_id": job["dataset_id"],
            "gpu": gpu,
            "gpu_uuid": job["gpu_uuid"],
            "pid": int(process.pid),
            "run_id": job["run_id"],
            "experiment_id": job["experiment_id"],
            "config": job["config"],
            "config_sha256": job["config_sha256"],
            "parameters": (STRUCTURE.get(f"{job['axis']}_parameters") if STRUCTURE else None),
            "log": job.get(f"{phase}_log"),
            "resume": bool(job.get("resume")),
        }, ensure_ascii=False) + "\n")
    log_line("command " + " ".join(command))
    return process


def main() -> int:
    import fcntl

    args = parse_args()
    configure(args.batch)
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    if args.check_only:
        verify(allowed)
        return 0
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another identity-pretraining scheduler holds the lock", file=sys.stderr)
        return 1
    structure = verify(allowed)
    STRUCTURE.update(structure)
    state = load_state(allowed)
    atomic_write(OPS / "plan.json", {
        "jobs": public_jobs(state),
        "gpus": allowed,
        "order": [job["job_key"] for job in state["jobs"]],
        "structure": {key: structure[key] for key in ("week_parameters", "road_parameters", "parameter_difference", "shared_init", "commit")},
    })
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    adopt_running(state)
    log_line(f"scheduler pid={os.getpid()} gpus={allowed}")
    running: dict[str, subprocess.Popen] = {}
    report_attempts = 0
    while True:
        stop_new = (OPS / "STOP").is_file()
        for job in state["jobs"]:
            for phase in ("train", "cluster", "intervene"):
                if job.get(f"{phase}_status") == "retry_pending":
                    prepare_retry(job, phase)
        try:
            cards = query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
        for key, process in list(running.items()):
            if process.poll() is not None:
                reclaim(key, process, state, running)
        for job in state["jobs"]:
            if job.get("train_status") == "running" and job["job_key"] not in {item.split(":", 1)[1] for item in running if item.startswith("train:")}:
                if not pid_alive(job.get("pid")):
                    note_train_finished(job, None)
            if job.get("cluster_status") == "running" and not any(item.endswith(job["job_key"]) and item.startswith("cluster:") for item in running):
                if not pid_alive(job.get("pid")):
                    note_cluster_finished(job, None)
            if job.get("intervene_status") == "running" and not any(item.endswith(job["job_key"]) and item.startswith("intervene:") for item in running):
                if not pid_alive(job.get("pid")):
                    note_intervene_finished(job, None)
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(int(job["gpu"]) for job in state["jobs"] if job.get("gpu") is not None and job.get("phase") in {"train", "intervene"})
        hold = foreign_hold()
        cluster_running = sum(1 for job in state["jobs"] if job.get("cluster_status") == "running")
        for job in state["jobs"]:
            if job.get("cluster_status") != "pending" or job.get("train_status") != "completed":
                continue
            if cluster_running >= 2:
                break
            if not job.get("run_directory"):
                located = locate_run(job) or finished_elsewhere(job)
                if located is None:
                    continue
                job["run_directory"] = located.as_posix()
            command = [
                PYTHON, "-m", BATCHES[BATCH]["cluster_module"],
                "--run-dir", job["run_directory"],
                "--output-dir", cluster_dir(job).as_posix(),
            ]
            process = launch_process(job, "cluster", command, None)
            job["cluster_status"] = "running"
            job["cluster_attempt"] = int(job.get("cluster_attempt") or 0) + 1
            job["phase"] = "cluster"
            job["pid"] = int(process.pid)
            job["gpu"] = None
            running[f"cluster:{job['job_key']}"] = process
            cluster_running += 1
            log_line(f"started cluster {job['job_key']} pid={process.pid}")
        if not stop_new and hold is None:
            pending_train = [job for job in state["jobs"] if job.get("train_status") == "pending"]
            for job in pending_train:
                free = [index for index in allowed if index in cards and index not in occupied]
                if not free:
                    log_line(f"no free GPU among {allowed}; {job['job_key']} stays pending")
                    break
                gpu = free[0]
                try:
                    fresh = query_gpus()
                except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                    log_line(f"nvidia-smi failed before launch ({exc})")
                    break
                if fresh[gpu]["pids"]:
                    occupied.add(gpu)
                    continue
                process = start_gpu_job(job, "train", gpu, fresh)
                if process is not None:
                    running[f"train:{job['job_key']}"] = process
                    occupied.add(gpu)
            still_training = any(job.get("train_status") in ACTIVE for job in state["jobs"])
            if not still_training:
                for job in state["jobs"]:
                    if job.get("intervene_status") != "pending":
                        continue
                    free = [index for index in allowed if index in cards and index not in occupied]
                    if not free:
                        break
                    gpu = free[0]
                    try:
                        fresh = query_gpus()
                    except (OSError, subprocess.CalledProcessError, RuntimeError):
                        break
                    if fresh[gpu]["pids"]:
                        occupied.add(gpu)
                        continue
                    process = start_gpu_job(job, "intervene", gpu, fresh)
                    if process is not None:
                        running[f"intervene:{job['job_key']}"] = process
                        occupied.add(gpu)
        elif hold is not None:
            log_line(hold)
        atomic_write(OPS / "state.json", {"gpus": allowed, "jobs": public_jobs(state), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        write_status(state)
        terminal = all(
            job.get("train_status") in {"completed", "failed"}
            and job.get("cluster_status") in {"completed", "failed", "blocked"}
            and job.get("intervene_status") in {"completed", "failed", "blocked"}
            for job in state["jobs"]
        )
        active = any(
            job.get(key) in ACTIVE
            for job in state["jobs"]
            for key in ("train_status", "cluster_status", "intervene_status")
        )
        if terminal and not active and not running:
            try:
                subprocess.run(
                    [PYTHON, "-m", BATCHES[BATCH]["report_module"], "--ops", str(OPS), "--audit", str(AUDIT)],
                    cwd=str(PROJECT_ROOT), check=True,
                )
                log_line("report written")
                return 0
            except subprocess.CalledProcessError as exc:
                report_attempts += 1
                log_line(f"report failed attempt={report_attempts} exit={exc.returncode}")
                if report_attempts >= 3:
                    return 1
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
